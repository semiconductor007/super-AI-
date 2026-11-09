"""Soft trajectory evidence relative to a frozen, predicted 2D table box."""

import numpy as np


FEATURE_NAMES = (
    "table_available", "table_reliability", "table_center_u", "table_center_v",
    "table_center_margin", "table_before_available", "table_after_available",
    "table_before_margin", "table_after_margin", "table_approach", "table_departure",
)
CONTEXT_SECONDS = 0.20
MIN_RELIABLE_CONFIDENCE = 0.75
MAX_POINTS_PER_SIDE = 3


def _signed_margin(uv):
    """Positive inside the projected box, negative outside it."""
    return np.minimum(uv, 1.0 - uv).min(axis=-1)


def features(video, observations, candidates, prior):
    """Return one feature row per candidate, with missing evidence set to zero.

    The caller supplies the frozen detector prior. The box is image-plane context,
    so neither proximity nor a transition across the box establishes contact.
    """
    result = np.zeros((len(candidates), len(FEATURE_NAMES)), dtype=np.float32)
    if not candidates or not prior or not prior["usable"]:
        return result

    bounds = np.asarray(prior["bounds"], dtype=np.float64)
    origin = bounds[:2]
    size = bounds[2:] - origin
    image_size = (video["width"], video["height"])
    if not (np.isfinite(bounds).all() and (size > 0).all() and
            (origin >= 0).all() and (bounds[2:] <= image_size).all()):
        raise ValueError("Invalid usable table prior bounds")

    def normalize(xy):
        return np.clip((xy - origin) / size, -2.0, 3.0)

    centers = np.asarray([(c["center_observation"]["x"], c["center_observation"]["y"])
                          for c in candidates], dtype=np.float64)
    center_times = np.asarray([c["native_pts_seconds"] for c in candidates], dtype=np.float64)
    center_uv = normalize(centers)
    center_margin = _signed_margin(center_uv)
    result[:, 0] = 1.0
    result[:, 1] = prior["reliability"]
    result[:, 2:4] = center_uv
    result[:, 4] = center_margin

    reliable = [(row["native_pts_seconds"], detection["x"], detection["y"])
                for row in observations if not row["center_is_padding"]
                and (detection := row["detection"]) is not None
                and detection["conf"] >= MIN_RELIABLE_CONFIDENCE]
    if not reliable:
        return result

    reliable = np.asarray(reliable, dtype=np.float64)
    times = reliable[:, 0]
    margins = _signed_margin(normalize(reliable[:, 1:]))
    before_end = np.searchsorted(times, center_times, side="left")
    before_start = np.maximum(before_end - MAX_POINTS_PER_SIDE,
                              np.searchsorted(times, center_times - CONTEXT_SECONDS))
    after_start = np.searchsorted(times, center_times, side="right")
    after_end = np.minimum(after_start + MAX_POINTS_PER_SIDE,
                           np.searchsorted(times, center_times + CONTEXT_SECONDS, side="right"))
    for i, (left, center_left, center_right, right) in enumerate(
            zip(before_start, before_end, after_start, after_end)):
        if left < center_left:
            before_margin = np.median(margins[left:center_left])
            result[i, 5] = 1.0
            result[i, 7] = before_margin
            result[i, 9] = center_margin[i] - before_margin
        if center_right < right:
            after_margin = np.median(margins[center_right:right])
            result[i, 6] = 1.0
            result[i, 8] = after_margin
            result[i, 10] = center_margin[i] - after_margin
    return result
