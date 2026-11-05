"""Independent 3D valley nominations; class decisions remain downstream."""
from __future__ import annotations

from collections import Counter
import math
import numpy as np

from .features import SpatialEvidence, MAX_CONNECTED_GAP_SECONDS, TIME_EPS

SOURCE = "spatial_3d_valley"
MIN_CONFIDENCE = .75
MAX_SIDE_SECONDS = .16
MIN_SIDE_OBSERVATIONS = 2


def nominate_3d(video, observations, evidence):
    """Nominate real observed centers independently of 2D motion candidates.

    Strict local minima use z(center)<z(previous), z(center)<=z(next). There is
    no height cutoff, score threshold or cooldown. Require two consecutive,
    confident and registered native observations on both sides within .16s;
    every neighboring time gap must be <=.08s. No interpolated center is made.
    """
    index = evidence if isinstance(evidence, SpatialEvidence) else SpatialEvidence(evidence)
    vid = video["clip_id"]
    if vid != index.video_id:
        raise ValueError("3D evidence belongs to a different video")
    by_frame = {r["native_frame"]: r for r in observations if not r["center_is_padding"]}
    proposals, reasons = [], Counter()
    for window in index.windows.values():
        if window["status"] != "inferred":
            reasons["model_unavailable"] += 1
            continue
        frame = window["center_frame_id"]
        row = by_frame.get(frame)
        if row is None or row["detection"] is None or row["detection"]["conf"] < MIN_CONFIDENCE:
            reasons["center_unavailable"] += 1
            continue
        candidate = dict(candidate_id=f"{vid}:{frame}", video_id=vid, native_frame=frame,
            native_pts_seconds=row["native_pts_seconds"], width=video["width"], height=video["height"],
            center_observation=dict(input_frame=row["input_frame"], **row["detection"]))
        # Shared extractor verifies exact center identity, times and finite XYZ.
        feature = index.extract(candidate)
        frames, times = window["native_frames"], window["actual_times_seconds"]
        c = window["center_token_index"]
        if c < MIN_SIDE_OBSERVATIONS or c + MIN_SIDE_OBSERVATIONS >= len(frames):
            reasons["insufficient_sides"] += 1
            continue
        lo, hi = c - MIN_SIDE_OBSERVATIONS, c + MIN_SIDE_OBSERVATIONS
        support_frames, support_times = frames[lo:hi + 1], times[lo:hi + 1]
        if (any(b != a + 1 for a, b in zip(support_frames, support_frames[1:])) or
                any(b - a > MAX_CONNECTED_GAP_SECONDS + TIME_EPS for a, b in zip(support_times, support_times[1:])) or
                times[c] - times[lo] > MAX_SIDE_SECONDS + TIME_EPS or
                times[hi] - times[c] > MAX_SIDE_SECONDS + TIME_EPS):
            reasons["disconnected_or_long_support"] += 1
            continue
        for token in range(lo, hi + 1):
            observed = by_frame.get(frames[token])
            if (observed is None or observed["detection"] is None or
                    observed["detection"]["conf"] < MIN_CONFIDENCE or
                    abs(observed["native_pts_seconds"] - times[token]) > TIME_EPS or
                    [observed["detection"][k] for k in ("x", "y")] != window["native_xy"][token]):
                raise ValueError("3D support differs from actual confident native observations")
        z = np.asarray(window["raw_xyz_m"], dtype=float)[:, 2]
        if not (z[c] < z[c - 1] and z[c] <= z[c + 1]):
            reasons["not_center_valley"] += 1
            continue
        candidate.update(sources=[SOURCE], source_evidence={SOURCE: dict(
            mechanism="strict_left_nonstrict_right_native_height_minimum",
            reference_frame_id=feature["provenance"]["reference_frame_id"],
            native_support_frames=support_frames, actual_support_times_seconds=support_times,
            raw_center_neighbor_heights_m=z[c - 1:c + 2].tolist(),
            height_threshold_applied=False, cooldown_applied=False,
            physical_accuracy_verified=False)})
        proposals.append(candidate)
        reasons["nominated"] += 1
    proposals.sort(key=lambda row: row["native_frame"])
    return proposals, dict(schema="spatial_3d_nominations.v1", video_id=vid,
        windows=len(index.windows), proposals=len(proposals), disposition=dict(reasons),
        confidence_threshold=MIN_CONFIDENCE, maximum_gap_seconds=MAX_CONNECTED_GAP_SECONDS,
        maximum_side_seconds=MAX_SIDE_SECONDS, minimum_side_observations=MIN_SIDE_OBSERVATIONS,
        requires_consecutive_native_observations=True, height_threshold_applied=False,
        cooldown_applied=False, gt_used=False, native_centers_preserved=True)
