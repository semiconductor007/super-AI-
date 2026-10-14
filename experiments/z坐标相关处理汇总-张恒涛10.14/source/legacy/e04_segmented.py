"""E04: deterministic shared-breakpoint x/y quadratic segmentation.

This module consumes observed ball tracks only. It neither reads annotations nor
reconstructs a contact coordinate. Quadratics are local image-space
approximations, not a claim about exact perspective-projected ball physics.
"""
from collections import Counter
import math

import numpy as np


PENALTIES = (6.0, 12.0, 24.0)
PROTOCOL = {
    "version": "e04_segmented_v1",
    "degree": 2,
    "window_frames": 25,
    "stride_frames": 6,
    "minimum_real_observations_per_segment": 5,
    "maximum_segments": 3,
    "maximum_observed_frame_gap": 2,
    "huber_delta": 1.5,
    "irls_iterations": 5,
    "residual_scale_pixels_at_1080p": 3.0,
    "confidence_floor": 0.05,
    "penalties": list(PENALTIES),
    "cost": "sum(confidence * Huber(joint_xy_residual / pixel_scale)) + penalty * (segments - 1)",
    "continuity_limit_normalized": 2.0,
    "continuity_interval_samples": 9,
    "cluster_radius_frames": 1,
    "minimum_supporting_windows": 2,
    "short_middle_segment_span_frames": 6,
    "unresolved_mean_robust_cost": 2.0,
    "unresolved_window_policy": "evidence only; no clustering, frame vote, reliable support, or continuity decision",
    "boundary_frame": "observed endpoint nearest the between-segment midpoint; ties choose earlier",
    "coordinates": "never reconstructed; caller retains original coordinate policy",
    "camera_motion": "external evidence only; missing evidence is explicitly unknown",
}


def _huber(r):
    delta = PROTOCOL["huber_delta"]
    return np.where(r <= delta, 0.5 * r * r, delta * (r - 0.5 * delta))


def _clean_tracks(tracks):
    """Invisible, nonfinite and duplicate-frame observations cannot create support."""
    observations, rejected = {}, Counter()
    for row in tracks:
        if not row.get("visible", True):
            rejected["invisible"] += 1
            continue
        try:
            frame = float(row.get("frame", row.get("frame_id")))
            x, y = float(row["x"]), float(row["y"])
            confidence = float(row.get("confidence", 1.0))
        except (TypeError, ValueError, KeyError):
            rejected["malformed"] += 1
            continue
        if not all(math.isfinite(v) for v in (frame, x, y, confidence)) or frame < 0 or frame != int(frame):
            rejected["nonfinite_or_invalid_frame"] += 1
            continue
        if confidence <= 0:
            rejected["nonpositive_confidence"] += 1
            continue
        frame = int(frame)
        if frame in observations:
            raise ValueError("Duplicate visible frame: %s" % frame)
        observations[frame] = (frame, x, y, min(1.0, max(PROTOCOL["confidence_floor"], confidence)))
    ordered = [observations[k] for k in sorted(observations)]
    runs = []
    for row in ordered:
        if not runs or row[0] - runs[-1][-1][0] > PROTOCOL["maximum_observed_frame_gap"]:
            runs.append([])
        runs[-1].append(row)
    return runs, dict(rejected)


def _fit_segment(rows, pixel_scale):
    frames = rows[:, 0]
    center = (frames[0] + frames[-1]) / 2.0
    time_scale = max(1.0, (frames[-1] - frames[0]) / 2.0)
    t = (frames - center) / time_scale
    design = np.column_stack((np.ones(len(t)), t, t * t))
    xy = rows[:, 1:3] / pixel_scale
    confidence = rows[:, 3]
    weights = confidence.copy()
    coeff = None
    for _ in range(PROTOCOL["irls_iterations"]):
        sqrt_weight = np.sqrt(weights)
        coeff, _, rank, _ = np.linalg.lstsq(design * sqrt_weight[:, None], xy * sqrt_weight[:, None], rcond=None)
        if rank < 3 or not np.isfinite(coeff).all():
            return None
        residual = np.linalg.norm(design @ coeff - xy, axis=1)
        weights = confidence * np.minimum(1.0, PROTOCOL["huber_delta"] / np.maximum(residual, 1e-12))
    cost = float(np.sum(confidence * _huber(residual)))
    return {"cost": cost, "coeff": coeff, "center": center, "time_scale": time_scale,
            "count": len(rows), "span": int(frames[-1] - frames[0]),
            "first": int(frames[0]), "last": int(frames[-1])}


def _at(fit, time):
    t = (time - fit["center"]) / fit["time_scale"]
    position = np.array([1.0, t, t * t]) @ fit["coeff"]
    velocity = (np.array([0.0, 1.0, 2.0 * t]) @ fit["coeff"]) / fit["time_scale"]
    return position, velocity


def _window_starts(first, last):
    width = PROTOCOL["window_frames"]
    end_start = max(first, last - width + 1)
    starts = list(range(first, end_start + 1, PROTOCOL["stride_frames"]))
    if starts[-1] != end_start:
        starts.append(end_start)
    return starts


def _optimize(fits, n, penalty):
    """Exact dynamic program over the cached robust segment costs.

    IRLS approximates each robust segment optimum. Conditional on those fixed
    costs, the partition is globally optimal within this local window and the
    three-segment bound. Ties prefer fewer segments, then earlier boundaries.
    """
    minimum = PROTOCOL["minimum_real_observations_per_segment"]
    states = {(0, 0): (0.0, ())}
    for k in range(1, PROTOCOL["maximum_segments"] + 1):
        for j in range(k * minimum, n + 1):
            best = None
            for i in range((k - 1) * minimum, j - minimum + 1):
                previous = states.get((k - 1, i))
                fit = fits.get((i, j))
                if previous is None or fit is None:
                    continue
                trial = (previous[0] + fit["cost"] + (penalty if k > 1 else 0.0), previous[1] + ((i, j),))
                if best is None or trial < best:
                    best = trial
            if best is not None:
                states[k, j] = best
    choices = [(state[0], k, state[1]) for (k, j), state in states.items() if j == n and k > 0]
    return min(choices) if choices else None


def _consolidate(evidence, camera_motion):
    def clusters(items):
        groups = []
        for item in sorted(items, key=lambda item: (item["frame"], item["window_id"])):
            # Bound total diameter, avoiding single-linkage chains merging
            # distinct close events. No distance uses ground truth.
            if not groups or item["frame"] - groups[-1][0]["frame"] > PROTOCOL["cluster_radius_frames"]:
                groups.append([])
            groups[-1].append(item)
        return groups

    # First establish clusters solely from reliable windows. Unresolved
    # evidence cannot bridge, shift, or fragment those clusters.
    groups = clusters([item for item in evidence if item["window_reliable"]])
    reliable_ranges = [(min(e["frame"] for e in group), max(e["frame"] for e in group)) for group in groups]
    unattached = []
    for item in evidence:
        if item["window_reliable"]:
            continue
        distances = [(max(lo - item["frame"], item["frame"] - hi, 0), index)
                     for index, (lo, hi) in enumerate(reliable_ranges)]
        nearest = min(distances) if distances else None
        if nearest is not None and nearest[0] <= PROTOCOL["cluster_radius_frames"]:
            groups[nearest[1]].append(item)
        else:
            unattached.append(item)
    groups.extend(clusters(unattached))
    candidates = []
    for group in groups:
        reliable = [item for item in group if item["window_reliable"]]
        # Unresolved windows remain inspectable evidence, but cannot promote a
        # one-window proposal or shift a usable candidate's time. When all
        # evidence is unresolved, retain its location only as an unknown record.
        usable_evidence = reliable if reliable else group
        frame_counts = Counter(item["frame"] for item in usable_evidence)
        frame = min(frame_counts, key=lambda key: (-frame_counts[key], key))
        windows = len({item["window_id"] for item in reliable})
        continuity = float(np.median([item["continuity_error_normalized"] for item in usable_evidence]))
        reasons = []
        if not reliable:
            reasons.append("all_supporting_windows_unresolved")
        if windows < PROTOCOL["minimum_supporting_windows"]:
            reasons.append("insufficient_window_support")
        if continuity > PROTOCOL["continuity_limit_normalized"]:
            reasons.append("discontinuous_segments")
        if any(item["short_middle_segment"] for item in usable_evidence):
            reasons.append("rapid_adjacent_change_unresolved")
        if camera_motion is True:
            reasons.append("camera_motion_evidence")
        camera_status = "unknown_not_measured" if camera_motion is None else ("motion_reported" if camera_motion else "stationary_reported")
        candidates.append({
            "frame": int(frame), "status": "unknown" if reasons else "candidate",
            "confidence": "low" if reasons else "medium",
            "unknown_reasons": reasons, "camera_motion_status": camera_status,
            "supporting_windows": windows,
            "total_evidence_windows": len({item["window_id"] for item in group}),
            "continuity_error_normalized_median": continuity,
            "evidence": group,
        })
    return sorted(candidates, key=lambda item: item["frame"])


def generate_candidates_many(tracks, penalties=PENALTIES, frame_size=(1920, 1080), camera_motion=None):
    """Reuse every robust fit for all predeclared penalties.

    ``tracks`` is an iterable of dictionaries with frame, x, y, confidence,
    visible. Only genuine visible measurements may be passed (no interpolated
    observations). ``camera_motion`` is optional external evidence, not an
    estimate made from the ball. Returns a dictionary keyed by numeric penalty.
    Candidate frames refer to original observations; x/y are deliberately absent.
    """
    penalties = tuple(float(p) for p in penalties)
    if not penalties or len(set(penalties)) != len(penalties) or any(p not in PENALTIES for p in penalties):
        raise ValueError("Only the three frozen penalties are accepted")
    if camera_motion is not None and not isinstance(camera_motion, bool):
        raise ValueError("camera_motion must be external bool evidence or None")
    width, height = map(float, frame_size)
    if not all(math.isfinite(v) and v > 0 for v in (width, height)):
        raise ValueError("Invalid frame_size")
    # Uniform resizing preserves the normalized geometry. Aspect ratio changes
    # require the caller to supply original pixel coordinates, not stretched ones.
    pixel_scale = PROTOCOL["residual_scale_pixels_at_1080p"] * height / 1080.0
    runs, rejected = _clean_tracks(tracks)
    raw = {p: [] for p in penalties}
    unknown = {p: Counter() for p in penalties}
    summaries = {p: [] for p in penalties}
    min_obs = PROTOCOL["minimum_real_observations_per_segment"]
    for run_id, run in enumerate(runs):
        if len(run) < 2 * min_obs:
            for p in penalties:
                unknown[p]["short_observed_run"] += 1
            continue
        rows = np.asarray(run, dtype=np.float64)
        fit_cache = {}
        for start in _window_starts(int(rows[0, 0]), int(rows[-1, 0])):
            selected = np.flatnonzero((rows[:, 0] >= start) & (rows[:, 0] < start + PROTOCOL["window_frames"]))
            if len(selected) < 2 * min_obs:
                for p in penalties:
                    unknown[p]["short_local_window"] += 1
                continue
            offset, n = int(selected[0]), len(selected)
            local = rows[selected]
            fits = {}
            for i in range(n - min_obs + 1):
                for j in range(i + min_obs, n + 1):
                    key = (offset + i, offset + j)
                    if key not in fit_cache:
                        fit_cache[key] = _fit_segment(rows[key[0]:key[1]], pixel_scale)
                    fits[i, j] = fit_cache[key]
            for p in penalties:
                optimum = _optimize(fits, n, p)
                if optimum is None:
                    unknown[p]["numerical_fit_failure"] += 1
                    continue
                objective, k, partition = optimum
                residual_cost = objective - p * (k - 1)
                window_reliable = residual_cost / n <= PROTOCOL["unresolved_mean_robust_cost"]
                window_id = "%d:%d" % (run_id, start)
                summaries[p].append({"window_id": window_id, "segments": k,
                    "objective": float(objective), "robust_cost": float(residual_cost), "observations": n,
                    "reliable": bool(window_reliable)})
                if not window_reliable:
                    unknown[p]["unresolved_high_residual_window"] += 1
                short_middle = k == 3 and fits[partition[1]]["span"] <= PROTOCOL["short_middle_segment_span_frames"]
                for left_range, right_range in zip(partition, partition[1:]):
                    left, right = fits[left_range], fits[right_range]
                    boundary = (left["last"] + right["first"]) / 2.0
                    # Both endpoints are observations; earlier wins the midpoint
                    # tie. No fitted intersection or new contact coordinate.
                    frame = left["last"]
                    lp, lv = _at(left, boundary)
                    rp, rv = _at(right, boundary)
                    # Contact can occur anywhere between these observations.
                    # Checking only their midpoint falsely rejects even exact
                    # piecewise quadratics meeting at either endpoint. This is
                    # a continuity compatibility check, not contact localization.
                    continuity_error = min(float(np.linalg.norm(_at(left, t)[0] - _at(right, t)[0]))
                        for t in np.linspace(left["last"], right["first"], PROTOCOL["continuity_interval_samples"]))
                    norm_product = float(np.linalg.norm(lv) * np.linalg.norm(rv))
                    cosine = None if norm_product < 1e-12 else float(np.clip(np.dot(lv, rv) / norm_product, -1, 1))
                    raw[p].append({"frame": frame, "boundary_interval": [left["last"], right["first"]],
                        "boundary_time_frames": boundary, "window_id": window_id,
                        "left_observations": left["count"], "right_observations": right["count"],
                        "left_span_frames": left["span"], "right_span_frames": right["span"],
                        "segments_in_window": k, "robust_cost": float(residual_cost),
                        "window_reliable": bool(window_reliable),
                        "penalized_cost": float(objective),
                        "gain_over_one_segment": float(fits[0, n]["cost"] - objective),
                        "continuity_error_normalized": continuity_error,
                        "midpoint_gap_normalized": float(np.linalg.norm(lp - rp)),
                        "velocity_direction_cosine": cosine,
                        "short_middle_segment": bool(short_middle)})
    result = {}
    for p in penalties:
        candidates = _consolidate(raw[p], camera_motion)
        for item in candidates:
            unknown[p].update(item["unknown_reasons"])
        if camera_motion is None:
            unknown[p]["camera_motion_not_measured"] = 1
        result[p] = {"penalty": p, "candidate_frames": [c["frame"] for c in candidates if c["status"] == "candidate"],
                     "candidates": candidates, "unknown": dict(unknown[p]),
                     "rejected_observations": rejected, "windows": summaries[p],
                     "protocol": dict(PROTOCOL), "pixel_scale": pixel_scale,
                     "camera_motion_status": "unknown_not_measured" if camera_motion is None else ("motion_reported" if camera_motion else "stationary_reported")}
    return result


def generate_candidates(tracks, penalty=12.0, frame_size=(1920, 1080), camera_motion=None):
    return generate_candidates_many(tracks, (penalty,), frame_size, camera_motion)[float(penalty)]
