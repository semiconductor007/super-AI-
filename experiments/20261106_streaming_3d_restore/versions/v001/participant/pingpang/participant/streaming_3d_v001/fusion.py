"""Fixed ordinal selection of current final 2D events and native 3D proposals.

The October z_auto/z_joint pipeline supplied reliable 3D primary proposals and
2D complements.  We retain that evidence ordering, not its 10-frame cooldown.
Final conflicts use the current dense+window pipeline's 0.08-second PTS rule.
No probability is invented for geometry and no third model is fitted.
"""
from __future__ import annotations

import math

from .events import nominate_events


POLICY = dict(
    schema="streaming_native_3d.fixed_fusion.v1",
    candidate_pool="Current final 2D events plus every reliable 3D nomination",
    support="Same native frame selected in dense_events or window_events; not a nearby frame or class score",
    tiers=["3D with same-frame selected 2D branch", "independent reliable 3D", "current final 2D"],
    within_3d_tier=["smaller absolute bottom height", "larger same-frame selected 2D margin", "earlier native time/frame"],
    within_2d_tier=["larger existing 2D margin", "earlier native time/frame"],
    selection="Greedy fixed ordinal ranking, then chronological output",
    conflict="Absolute native PTS difference strictly below minimum separation",
    geometry_probability_calibrated=False,
    unknown_3d_policy="Preserve the exact current 2D event list",
    source_rules=["20261021_static_revisit/.../z_auto_v001/engine.py: reliable 3D primary",
                  "20261021_static_revisit/.../z_joint_v001/fusion.py: independent 2D complement",
                  "20261105_coverage_aware_events/.../event_decision_v001/selection.py: native-time 80ms separation"],
)


def _margin(event):
    probabilities = [float(value) for value in event["probabilities"]]
    if (len(probabilities) != 3 or
            not all(math.isfinite(value) and 0 <= value <= 1 for value in probabilities) or
            abs(sum(probabilities)-1) > 1e-5 or probabilities[0] <= max(probabilities[1:])):
        raise ValueError("Selected 2D event must retain finite table-winning probabilities")
    return math.log(max(probabilities[0], 1e-30)) - math.log(max(probabilities[1], probabilities[2], 1e-30))


def _identity(event):
    values = [event["pts_seconds"], event["x"], event["y"]]
    if not all(isinstance(value, (int, float)) and math.isfinite(value) for value in values):
        raise ValueError("Nonfinite fusion event native identity")
    return tuple(values)


def fuse_result(two_d_result, evidence, *, minimum_separation_seconds=.08):
    """Keep all parent fields and return final events plus explicit audit rows.

Only current final 2D events enter the pool as pure 2D candidates.  A branch
event removed by the parent's fusion can only re-enter at the exact frame of
a reliable independent 3D nomination.  Inputs and original event dictionaries
are never mutated; no-3D fallback preserves even the original list object.
"""
    if (isinstance(minimum_separation_seconds, bool) or
            not math.isfinite(minimum_separation_seconds) or minimum_separation_seconds <= 0):
        raise ValueError("Invalid native conflict separation")
    nominations = nominate_events(evidence)
    output = dict(two_d_result)
    diagnostics = dict(policy=dict(POLICY), minimum_separation_seconds=minimum_separation_seconds,
                       status="not_applied", reason="no_reliable_3d_nomination", decisions=[],
                       input_2d_events=len(two_d_result["events"]),
                       input_3d_nominations=len(nominations["events"]))
    output.update(three_d_events=nominations["events"], three_d_diagnostics=nominations,
                  fusion_diagnostics=diagnostics)
    if not nominations["events"]:
        diagnostics["exact_2d_fallback"] = True
        diagnostics["output_events"] = len(two_d_result["events"])
        return output

    final_2d, branch_support = {}, {}
    for event in two_d_result["events"]:
        frame = event["frame_id"]
        if frame in final_2d:
            raise ValueError("Duplicate final 2D frame")
        _identity(event)
        final_2d[frame] = event
    for name in ("dense_events", "window_events"):
        for event in two_d_result[name]:
            _identity(event)
            branch_support.setdefault(event["frame_id"], []).append((name, event, _margin(event)))

    pool = {}
    for frame, event in final_2d.items():
        margin = _margin(event)
        pool[frame] = dict(frame_id=frame, event=event, tier=2,
                          rank=(2, -margin, event["pts_seconds"], frame),
                          origins=["current_final_2d"], support=[], bottom_height_m=None)
    for event in nominations["events"]:
        frame = event["frame_id"]
        identity = _identity(event)
        support = branch_support.get(frame, [])
        if any(_identity(selected) != identity for _, selected, _ in support):
            raise ValueError("Same-frame 2D/3D support must preserve identical native PTS/XY")
        if frame in final_2d and _identity(final_2d[frame]) != identity:
            raise ValueError("Final 2D/3D shared frame has inconsistent original coordinates")
        tier = 0 if support else 1
        margin = max((margin for _, _, margin in support), default=0.)
        # Preserve an already-final parent's exact event fields at shared frames.
        selected_event = final_2d.get(frame, event)
        pool[frame] = dict(frame_id=frame, event=selected_event, tier=tier,
            rank=(tier, abs(event["z_bottom_m"]), -margin, event["pts_seconds"], frame),
            origins=["native_3d"] + (["current_final_2d"] if frame in final_2d else []),
            support=[name for name, _, _ in support], bottom_height_m=event["z_bottom_m"])

    selected = []
    for candidate in sorted(pool.values(), key=lambda row: row["rank"]):
        time = candidate["event"]["pts_seconds"]
        conflicts = [row for row in selected
                     if abs(time-row["event"]["pts_seconds"]) < minimum_separation_seconds-1e-12]
        accepted = not conflicts
        diagnostics["decisions"].append(dict(frame_id=candidate["frame_id"],
            pts_seconds=time, accepted=accepted, tier=candidate["tier"],
            origins=candidate["origins"], same_frame_selected_branch_support=candidate["support"],
            z_bottom_m=candidate["bottom_height_m"], rank=list(candidate["rank"]),
            reason="selected_by_fixed_evidence_order" if accepted else "native_time_conflict",
            conflicting_selected_frames=[row["frame_id"] for row in conflicts]))
        if accepted:
            selected.append(candidate)
    selected.sort(key=lambda row: (row["event"]["pts_seconds"], row["frame_id"]))
    output["events"] = [row["event"] for row in selected]
    output_frames = {row["frame_id"] for row in selected}
    diagnostics.update(status="applied", reason="reliable_3d_joined_current_2d",
        exact_2d_fallback=False, output_events=len(selected),
        added_frames=sorted(output_frames-set(final_2d)),
        removed_2d_frames=sorted(set(final_2d)-output_frames),
        pure_2d_unselected_rows_reintroduced=False)
    return output
