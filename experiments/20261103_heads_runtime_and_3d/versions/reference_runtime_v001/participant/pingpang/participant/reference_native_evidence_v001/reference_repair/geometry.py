"""Fixed-corner homography with spatially distributed held-out support.

This module neither refits coordinates nor loads a model. A usable result is
geometric support, not a physical-accuracy guarantee. The source observations
and their raw visibility are immutable evidence; only effective_visibility is
intended for a subsequent, separately authorized lifting call.
"""
from __future__ import annotations

import json
import numpy as np

from ._legacy_quality import quality as strict_quality

LEGACY_SHA256 = "5b3879480982e753d1ecc88fdcd2b746d926d203a767c6167eeebf2366573e6c"
PROTOCOL_SHA256 = "83ed272755b6c17182a4ac691a3e14861689c7be6f26570ca52fc4ef6b7d2e78"
PLANAR_EXTRA_IDS = (2, 3, 6, 7, 8, 11, 12)
SUPPORT_GROUPS = ((11,), (12,), (2, 6), (3, 7))
NONPLANAR_IDS = (9, 10)


def evaluate_reference(points, visibility, *, width, height):
    """Return strict/repair diagnostics and raw/effective visibility lists.

Invalid or nonfinite inputs/execution outputs raise; ordinary insufficient
geometry returns usable=False. No caller may infer from a rejected result.
The four raw corners always define H. Extra points are held out of fitting,
but are predictions of the same model, not independent measurements or GT.
"""
    if (isinstance(width, (bool, np.bool_)) or isinstance(height, (bool, np.bool_))
            or not np.isfinite([width, height]).all()
            or min(width, height) <= 0 or int(width) != width or int(height) != height):
        raise ValueError("Native width and height must be positive integers")
    xy = np.asarray(points, dtype=float)
    vis = np.asarray(visibility)
    if xy.shape != (13, 2) or vis.shape != (13,):
        raise ValueError("Expected thirteen native XY points and visibility values")
    if not np.isfinite(xy).all() or not np.isin(vis, [0, 1]).all():
        raise ValueError("Nonfinite coordinates or invalid visibility")
    strict = strict_quality(xy, vis.astype(bool), int(width), int(height))
    # Do not allow a numerical execution fault to become ordinary unknown.
    json.dumps(strict, allow_nan=False)
    inliers = []
    outliers = []
    if "extra_residuals_px" in strict:
        for index, residual in zip(strict["extra_ids"], strict["extra_residuals_px"]):
            (inliers if residual <= strict["limit_px"] else outliers).append(index)
    groups = [{"ids": list(group), "inlier_ids": [i for i in group if i in inliers],
               "satisfied": any(i in inliers for i in group)} for group in SUPPORT_GROUPS]
    result = {
        "schema": "robust_table_reference.v1",
        "usable": strict["usable"],
        "status": "available" if strict["usable"] else "unavailable",
        "branch": "strict", "reason": strict["reason"],
        "raw_keypoints_xy": xy.tolist(), "raw_visibility": vis.tolist(),
        "effective_visibility": vis.tolist(),
        "strict_geometry": strict,
        "support_groups": groups, "inlier_ids": inliers, "outlier_ids": outliers,
        "excluded_planar_ids": [],
        "unobserved_planar_ids": [i for i in PLANAR_EXTRA_IDS
                                  if not vis[i] or not (0 <= xy[i, 0] < width
                                                       and 0 <= xy[i, 1] < height)],
        "homography_refit": False,
        "nonplanar_ids_unchanged": list(NONPLANAR_IDS),
        "physical_accuracy_verified": False,
    }
    if strict["usable"] or strict["reason"] != "extra_planar_disagreement":
        return result
    excluded = [i for i in PLANAR_EXTRA_IDS if i not in inliers]
    effective = vis.copy()
    effective[excluded] = 0
    accepted = all(group["satisfied"] for group in groups)
    result.update(
        branch="repair", usable=accepted,
        status="available" if accepted else "unavailable",
        reason=("independent_planar_support_not_calibrated" if accepted
                else "required_independent_support_unavailable"),
        effective_visibility=effective.tolist(), excluded_planar_ids=excluded,
    )
    return result
