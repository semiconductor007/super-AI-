"""Label-free arbitration evidence on every original native candidate.

Existence and conditional location remain separate evidence. The base logits
are uncalibrated behavior-preserving priors, not fused calibrated probabilities.
All member indices refer to the passed single-video candidate list.
"""
import math
import numpy as np

from ..event_decision_v001.selection import select_events
from ..event_window_v001.selection import select_window_events
from ..event_union_v001.runtime import combine_events

FEATURE_NAMES = (
    "old_table", "old_racket", "old_background",
    "center_window_table", "center_window_racket", "center_window_background",
    "cover_window_table", "cover_window_racket", "cover_window_background",
    "cover_table_logit_minus_max", "cover_racket_logit_minus_max",
    "cover_table_argmax", "cover_table_argmax_delta_80ms", "cover_center_delta_80ms",
    "old_selected", "window_selected", "union_selected",
    "nearest_old_delta_80ms", "nearest_old_present",
    "nearest_window_delta_80ms", "nearest_window_present",
    "detector_confidence", "center_window_span_seconds", "center_window_log_member_count",
    "p1_anchor", "e03_anchor",
)


def build_features(candidates, windows, old_probs, presence, locations):
    candidates, windows = list(candidates), list(windows)
    n = len(candidates)
    old_probs, presence, locations = [np.asarray(x, dtype=np.float64)
                                     for x in (old_probs, presence, locations)]
    if (old_probs.shape != (n, 3) or presence.shape != (len(windows), 3)
            or locations.shape != (n, 2)):
        raise ValueError("Expert evidence shape differs from native candidates/windows")
    if not all(np.isfinite(x).all() for x in (old_probs, presence, locations)):
        raise ValueError("Expert evidence must be finite")
    old_events = select_events(candidates, old_probs)
    window_events = select_window_events(candidates, windows, presence, locations)
    union_events = combine_events(old_events, window_events)
    selected_frames = [{e["frame_id"] for e in events}
                       for events in (old_events, window_events, union_events)]
    frame_to_row = {c["native_frame"]: i for i, c in enumerate(candidates)}
    if len(frame_to_row) != n or len({c["video_id"] for c in candidates}) > 1:
        raise ValueError("Features require unique candidates from one video")
    center_windows, covering = {}, [[] for _ in candidates]
    for wi, window in enumerate(windows):
        center, members = window["center_row_index"], window["member_rows"]
        if (center in center_windows or center not in members
                or any(i < 0 or i >= n for i in members)
                or candidates[center]["native_frame"] != window["center_frame"]):
            raise ValueError("One reliable original window is required per candidate")
        center_windows[center] = wi
        for i in members:
            covering[i].append(wi)
    if set(center_windows) != set(range(n)):
        raise ValueError("Every candidate must retain its center window")
    margins = [math.log(max(p[0], 1e-30)) - math.log(max(p[1], p[2], 1e-30))
               for p in presence]
    features, base_logits = np.zeros((n, 26), dtype=np.float64), np.zeros((n, 3), dtype=np.float64)
    strongest_indices = []
    for i, candidate in enumerate(candidates):
        center_index = center_windows[i]
        center = windows[center_index]
        strongest_index = min(covering[i], key=lambda j:
            (-margins[j], windows[j]["center_frame"], windows[j]["window_index"]))
        strongest_indices.append(windows[strongest_index]["window_index"])
        strongest = windows[strongest_index]
        members = strongest["member_rows"]
        table_argmax = min(members, key=lambda j: (-locations[j, 0], candidates[j]["native_frame"]))
        t, frame = candidate["native_pts_seconds"], candidate["native_frame"]
        row = list(old_probs[i]) + list(presence[center_index]) + list(presence[strongest_index])
        row += [locations[i, 0] - np.max(locations[members, 0]),
                locations[i, 1] - np.max(locations[members, 1]), float(i == table_argmax),
                (t - candidates[table_argmax]["native_pts_seconds"]) / .08,
                (t - candidates[strongest["center_row_index"]]["native_pts_seconds"]) / .08]
        row += [float(frame in selected) for selected in selected_frames]
        for selected in selected_frames[:2]:
            eligible = [j for j in center["member_rows"] if candidates[j]["native_frame"] in selected]
            if eligible:
                nearest = min(eligible, key=lambda j:
                    (abs(t - candidates[j]["native_pts_seconds"]), candidates[j]["native_frame"]))
                row += [(t - candidates[nearest]["native_pts_seconds"]) / .08, 1.]
            else:
                row += [0., 0.]
        row += [candidate["center_observation"]["conf"], center["end_time"] - center["start_time"],
                math.log1p(len(center["member_rows"])),
                float("p1_precooldown" in candidate["sources"]), float("e03_R12" in candidate["sources"])]
        features[i] = row
    for event in union_events:
        base_logits[frame_to_row[event["frame_id"]]] = np.log(np.maximum(event["probabilities"], 1e-30))
    if not np.isfinite(features).all():
        raise ValueError("Arbitration features must be finite")
    return features, base_logits, dict(old_events=old_events, window_events=window_events,
        union_events=union_events, strongest_window_indices=strongest_indices,
        candidates_retained=n, local_candidate_gate=False)


def fit_statistics(legal_features):
    """Caller supplies only its legal training-side crossfit rows."""
    values = np.asarray(legal_features, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 26 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Expected nonempty finite training-side features")
    constant = np.ptp(values, axis=0) == 0
    std = values.std(axis=0)
    std[constant] = 1.
    return dict(feature_names=list(FEATURE_NAMES), mean=values.mean(axis=0).tolist(), std=std.tolist(),
                constant_features=[FEATURE_NAMES[i] for i in np.flatnonzero(constant)])


def transform(features, statistics):
    if tuple(statistics["feature_names"]) != FEATURE_NAMES:
        raise ValueError("Fusion normalization feature order differs")
    values = np.asarray(features, dtype=np.float64)
    mean, std = np.asarray(statistics["mean"]), np.asarray(statistics["std"])
    if (values.ndim != 2 or values.shape[1] != 26 or mean.shape != (26,) or std.shape != (26,)
            or not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0)):
        raise ValueError("Fusion normalization has invalid dimensions or statistics")
    result = ((values - mean) / std).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Normalized fusion features must be finite")
    return result
