"""Previous geometry head plus fixed cross-window stability observations."""
import numpy as np

FEATURES = [
    "z_bottom_m", "abs_z_bottom_m", "table_edge_margin_m",
    "z_left_slope_m_s", "z_right_slope_m_s", "z_slope_change_m_s",
    "z_left1_minus_center_m", "z_right1_minus_center_m",
    "center_minus_window_min_z_m", "z_range_m",
    "left_support_s", "right_support_s", "observation_max_gap_s",
    "center_observation_confidence", "minimum_observation_confidence",
    "reference_effective_visible_fraction", "reference_residual_max_over_limit",
    "registration_center_train_inlier_ratio", "registration_center_holdout_p75_px",
    "native_x_left_velocity_image_s", "native_x_right_velocity_image_s",
    "native_y_left_velocity_image_s", "native_y_right_velocity_image_s",
    "cross_window_count", "cross_window_z_median_m", "cross_window_z_iqr_m",
    "cross_window_z_mad_m", "cross_window_z_range_m",
    "cross_window_xyz_median_distance_m", "cross_window_height_sign_agreement",
    "cross_window_motion_support_count", "cross_window_left_slope_iqr_m_s",
    "cross_window_right_slope_iqr_m_s", "cross_window_slope_change_median_m_s",
    "cross_window_valley_fraction",
]


def matrix(rows):
    return np.asarray([[np.nan if (row["consistency_features"] if k.startswith("cross_window_")
                                  else row["geometry_features"]).get(k) is None
                        else float((row["consistency_features"] if k.startswith("cross_window_")
                                    else row["geometry_features"])[k]) for k in FEATURES]
                       for row in rows], dtype=np.float64)


def normalize(x, normalizer):
    missing = ~np.isfinite(x)
    mean, scale = (np.asarray(normalizer[k]) for k in ("mean", "scale"))
    z = np.clip((np.where(missing, mean, x)-mean)/scale, -5., 5.)
    return np.concatenate([z, missing.astype(float)], axis=1).astype(np.float32)


def probabilities(x, weights):
    logits = normalize(x, weights["normalizer"]) @ np.asarray(weights["weight"]).T
    logits += np.asarray(weights["bias"])
    exp = np.exp(logits-logits.max(axis=1, keepdims=True))
    return exp/exp.sum(axis=1, keepdims=True)


def choose(two_d, nominations, by_frame, minimum_separation=.08):
    """Learned 3D acceptance; frozen 2D remains complete, old pool is unchanged.

    Raw 2D model scores do not veto an independent geometry nomination. Same-frame
    selected branch support keeps its old ordinal priority; geometry margins
    replace the assumption that smaller estimated height is more trustworthy.
    """
    if not nominations:
        return two_d["union"], {"fallback": True, "accepted_geometry": 0}
    pool = {}
    for event in two_d["union"]:
        p = np.asarray(event["probabilities"])
        margin = np.log(max(p[0], 1e-30))-np.log(max(p[1], p[2], 1e-30))
        pool[event["frame_id"]] = ((2, -margin, event["pts_seconds"]), event)
    support = {e["frame_id"] for branch in ("dense", "window") for e in two_d[branch]}
    accepted = 0
    for event in nominations:
        p = by_frame[event["frame_id"]]
        if p[0] <= max(p[1:]):
            continue
        accepted += 1
        margin = np.log(max(p[0], 1e-30))-np.log(max(p[1], p[2], 1e-30))
        rank = (0 if event["frame_id"] in support else 1, -margin, event["pts_seconds"])
        pool[event["frame_id"]] = (rank, event)
    if accepted == 0:
        return two_d["union"], {"fallback": True, "accepted_geometry": 0}
    selected = []
    for _, event in sorted(pool.values(), key=lambda item: item[0]):
        if all(abs(event["pts_seconds"]-e["pts_seconds"]) >= minimum_separation-1e-12
               for e in selected):
            selected.append(event)
    return sorted(selected, key=lambda e: e["pts_seconds"]), {
        "fallback": False, "accepted_geometry": accepted}
