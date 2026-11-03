"""Marginal class loss over legal interval-frame assignments, without fitting.

Intervals are inclusive zero-based ROW INDICES ON THE PROVIDED LOGIT AXIS.
They are not native media frame IDs unless the caller explicitly uses that
same axis. No FPS conversion, frame shift, resampling or midpoint label occurs.

Callers provide legal_frame_mask = usable observation AND usable supervision;
unknown or missing frames must be False. Ineligible events are excluded rather
than labelled as background. Eligible overlapping contacts occupy distinct
latent rows, with ordering required only for disjoint original intervals.
"""
from __future__ import annotations

import itertools
import math

import torch


def _integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _mask_list(mask):
    if isinstance(mask, torch.Tensor):
        if mask.ndim != 1 or mask.dtype != torch.bool:
            raise ValueError("legal_frame_mask must be a one-dimensional bool mask")
        values = mask.detach().cpu().tolist()
    else:
        values = list(mask)
    if not values or any(type(value) is not bool for value in values):
        raise ValueError("legal_frame_mask must contain explicit bool values and be nonempty")
    return values


def prepare_interval_targets(events, legal_frame_mask, *, num_classes=2,
                             max_assignments=200000):
    """Build inspectable targets from event dictionaries and a legal-row mask.

    Each event: {event_id: str, class_index: int, frame_interval: [a,b],
                 eligible: bool (optional, defaults True)}.
    Class indices are explicit: callers must use the selected head's classes.
    Returns groups, excluded-event reasons, and the exact mask/frame-axis size.
    An event with no legal row is excluded. An overlapping group with no distinct
    ordered assignment is entirely excluded; a combinatorial overflow raises.
    """
    if not _integer(num_classes) or num_classes < 2:
        raise ValueError("num_classes must be an integer >= 2")
    if not _integer(max_assignments) or max_assignments <= 0:
        raise ValueError("max_assignments must be a positive integer")
    mask = _mask_list(legal_frame_mask)
    frame_count = len(mask)
    usable, excluded, seen = [], [], set()
    for event in events:
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id or event_id in seen:
            raise ValueError("Each event needs a unique nonempty event_id")
        seen.add(event_id)
        cls = event.get("class_index")
        bounds = event.get("frame_interval")
        eligible = event.get("eligible", True)
        if type(eligible) is not bool:
            raise ValueError("eligible must be an explicit bool")
        if not _integer(cls) or not 0 <= cls < num_classes:
            raise ValueError("Event class_index is outside the selected head classes")
        if (not isinstance(bounds, (list, tuple)) or len(bounds) != 2
                or not all(_integer(x) for x in bounds)):
            raise ValueError("frame_interval must contain two inclusive integer row indices")
        start, end = bounds
        if not 0 <= start <= end < frame_count:
            raise ValueError("Event interval lies outside the logit frame axis")
        if not eligible:
            excluded.append({"event_id": event_id, "reason": "event_ineligible"})
            continue
        frames = [i for i in range(start, end + 1) if mask[i]]
        if not frames:
            excluded.append({"event_id": event_id, "reason": "no_legal_observed_supervised_frame"})
            continue
        usable.append({"event_id": event_id, "class_index": cls,
                       "frame_interval": [start, end], "frames": frames})
    usable.sort(key=lambda e: (*e["frame_interval"], e["event_id"]))
    clusters = []
    for event in usable:
        if not clusters or event["frame_interval"][0] > max(e["frame_interval"][1] for e in clusters[-1]):
            clusters.append([])
        clusters[-1].append(event)
    groups = []
    for group in clusters:
        count = math.prod(len(e["frames"]) for e in group)
        if count > max_assignments:
            raise ValueError("Interval assignment count exceeds the explicit safety limit")
        assignments = []
        for path in itertools.product(*(event["frames"] for event in group)):
            if len(set(path)) != len(path):
                continue
            if any(a["frame_interval"][1] < b["frame_interval"][0] and path[i] >= path[j]
                   for i, a in enumerate(group) for j, b in enumerate(group) if i != j):
                continue
            assignments.append(list(path))
        if not assignments:
            excluded.extend({"event_id": e["event_id"], "reason": "no_distinct_ordered_legal_assignment"}
                            for e in group)
            continue
        groups.append({"events": group, "assignments": assignments})
    return {"frame_count": frame_count, "num_classes": num_classes,
            "legal_frame_mask": mask, "groups": groups, "excluded": excluded,
            "supervised_event_count": sum(len(g["events"]) for g in groups)}


def interval_nll(logits, targets):
    """Mean per-event negative log marginalized class probability.

    Accepts exactly [T,C] logits for one sequence. Assignments have a uniform
    prior, matching the old interval-loss definition. No background supervision
    is invented outside the supplied events. All-excluded targets raise instead
    of silently performing an empty/zero-loss training step.
    """
    if (not isinstance(logits, torch.Tensor) or logits.ndim != 2
            or not logits.is_floating_point() or not bool(torch.isfinite(logits).all())):
        raise ValueError("interval_nll requires finite floating [frame,class] logits")
    if tuple(logits.shape) != (targets["frame_count"], targets["num_classes"]):
        raise ValueError("Logit frame/class axes differ from prepared targets")
    mask = _mask_list(targets["legal_frame_mask"])
    if len(mask) != logits.shape[0] or not targets["groups"]:
        raise ValueError("No eligible interval supervision or inconsistent mask")
    logp = torch.log_softmax(logits, dim=-1)
    parts, count = [], 0
    for group in targets["groups"]:
        events, assignments = group["events"], group["assignments"]
        if not events or not assignments:
            raise ValueError("Empty interval group")
        for path in assignments:
            if len(path) != len(events) or len(set(path)) != len(path):
                raise ValueError("Interval assignment must use distinct rows for every event")
            for frame, event in zip(path, events):
                if (not _integer(frame) or not 0 <= frame < len(mask) or not mask[frame]
                        or frame not in event["frames"]):
                    raise ValueError("Assignment uses an illegal, missing or out-of-interval row")
            if any(a["frame_interval"][1] < b["frame_interval"][0] and path[i] >= path[j]
                   for i, a in enumerate(events) for j, b in enumerate(events) if i != j):
                raise ValueError("Assignment violates proven interval order")
        classes = [e["class_index"] for e in events]
        if any(not _integer(c) or not 0 <= c < logits.shape[1] for c in classes):
            raise ValueError("Event class is outside logits")
        paths = torch.tensor(assignments, dtype=torch.long, device=logits.device)
        class_tensor = torch.tensor(classes, dtype=torch.long, device=logits.device)
        scores = logp[paths, class_tensor[None]].sum(dim=1)
        parts.append(-(torch.logsumexp(scores, dim=0) - math.log(len(assignments))))
        count += len(events)
    if count != targets["supervised_event_count"] or count == 0:
        raise ValueError("Supervised event count differs from prepared targets")
    return torch.stack(parts).sum() / count
