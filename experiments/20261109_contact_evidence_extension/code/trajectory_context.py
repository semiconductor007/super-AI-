"""Native-time path evidence for fixed event candidates.

The old representation samples +/-280 ms and summarizes independent +/-120 ms
side fits. Here the outer band supplies additional measurements, and the inner
fit compares a smooth path against a continuous path with a velocity change at
the candidate. A velocity change can be caused by either type of contact.
"""

import numpy as np


OLD_RADIUS_SECONDS = 0.28
OUTER_RADIUS_SECONDS = 0.56
INNER_RADIUS_SECONDS = 0.20
MAX_GAP_SECONDS = 0.08
RELIABLE_MINIMUM = 0.75
EPS = 1e-10

ARM_FEATURES = (
    "far_observed_fraction", "far_reliable_fraction", "connected_reach_seconds",
    "nearest_reliable_delay_seconds", "far_fit_known", "far_speed_heights_per_second",
    "near_far_velocity_delta_heights_per_second",
)
FEATURE_NAMES = tuple(f"{side}_{name}" for side in ("before", "after") for name in ARM_FEATURES) + (
    "path_fit_known", "smooth_rms_heights", "hinge_rms_heights",
    "hinge_velocity_delta_heights_per_second", "hinge_direction_cosine", "hinge_center_error_heights",
)


def _velocity(t, xy):
    centered = t - t.mean()
    return (centered @ xy) / (centered @ centered)


def _arm(pts, xy, observed, reliable, frames, center, output):
    """Use only the uninterrupted reliable arm extending away from the center."""
    ages = np.abs(pts[frames] - pts[center])
    far = frames[ages > OLD_RADIUS_SECONDS + EPS]
    if len(far):
        output[:2] = (observed[far].mean(), reliable[far].mean())

    present = reliable[frames]
    frames, ages = frames[present], ages[present]
    output[3] = ages[0] if len(ages) else OUTER_RADIUS_SECONDS + MAX_GAP_SECONDS
    breaks = np.flatnonzero(np.diff(ages, prepend=0.0) > MAX_GAP_SECONDS + EPS)
    if len(breaks):
        frames, ages = frames[:breaks[0]], ages[:breaks[0]]
    if len(frames):
        output[2] = ages[-1]

    near_frames = frames[ages <= INNER_RADIUS_SECONDS + EPS]
    far_frames = frames[ages > OLD_RADIUS_SECONDS + EPS]
    if len(far_frames) >= 2:
        far_velocity = _velocity(pts[far_frames], xy[far_frames])
        output[4:6] = (1.0, np.linalg.norm(far_velocity))
        if len(near_frames) >= 2:
            near_velocity = _velocity(pts[near_frames], xy[near_frames])
            output[6] = np.linalg.norm(near_velocity - far_velocity)
    return near_frames


def _path_fit(t, points, center, output):
    """Compare two equal-size fits in image heights at actual timestamps."""
    one = np.ones(len(t))
    smooth = np.column_stack((one, t, t ** 2))
    hinge = np.column_stack((one, t, np.maximum(t, 0.0)))
    smooth_coef = np.linalg.lstsq(smooth, points, rcond=None)[0]
    hinge_coef = np.linalg.lstsq(hinge, points, rcond=None)[0]
    smooth_rms = np.linalg.norm(points - smooth @ smooth_coef) / np.sqrt(len(t))
    hinge_rms = np.linalg.norm(points - hinge @ hinge_coef) / np.sqrt(len(t))
    before = hinge_coef[1]
    after = before + hinge_coef[2]
    speed_product = np.linalg.norm(before) * np.linalg.norm(after)
    direction = np.clip(before @ after / speed_product, -1.0, 1.0) if speed_product > EPS else 0.0
    center_error = np.linalg.norm(center - hinge_coef[0]) if np.isfinite(center).all() else 0.0
    output[:] = (1.0, smooth_rms, hinge_rms, np.linalg.norm(hinge_coef[2]), direction, center_error)


def features(video, observations, candidates):
    """Return candidate-order float32 features from one original or augmented view.

    A single pass indexes frames. Each candidate then reads only +/-560 ms
    using native PTS. Coordinates use image height on both axes. The fit-known
    and support features identify where zeros represent unavailable evidence.
    """
    pts = np.asarray(video["pts_seconds"], dtype=np.float64)
    height = float(video["height"])
    if (pts.shape != (video["frame_count"],) or not np.isfinite(pts).all()
            or (np.diff(pts) <= 0.0).any() or not np.isfinite(height) or height <= 0.0):
        raise ValueError("Expected strictly increasing native PTS and positive image height")

    xy = np.full((len(pts), 2), np.nan)
    reliable = np.zeros(len(pts), dtype=bool)
    for row in observations:
        point = row["detection"]
        if row["center_is_padding"] or point is None:
            continue
        frame = row["native_frame"]
        xy[frame] = (point["x"] / height, point["y"] / height)
        reliable[frame] = point["conf"] >= RELIABLE_MINIMUM

    observed = np.isfinite(xy).all(axis=1)
    reliable &= observed
    centers = np.fromiter((row["native_frame"] for row in candidates), dtype=np.intp, count=len(candidates))
    lower = np.searchsorted(pts, pts[centers] - OUTER_RADIUS_SECONDS - EPS)
    upper = np.searchsorted(pts, pts[centers] + OUTER_RADIUS_SECONDS + EPS, side="right")
    result = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float32)
    arm_width = len(ARM_FEATURES)
    for center, lo, hi, output in zip(centers, lower, upper, result):
        before = _arm(pts, xy, observed, reliable, np.arange(center - 1, lo - 1, -1), center, output[:arm_width])
        after = _arm(pts, xy, observed, reliable, np.arange(center + 1, hi), center, output[arm_width:2 * arm_width])
        if len(before) >= 2 and len(after) >= 2:
            support = np.concatenate((before[::-1], after))
            _path_fit(pts[support] - pts[center], xy[support], xy[center], output[2 * arm_width:])
    return result
