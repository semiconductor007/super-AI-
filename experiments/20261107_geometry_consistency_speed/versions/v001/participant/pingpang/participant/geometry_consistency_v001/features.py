"""Label-free consistency of overlapping lifting windows at one observation.

These correlated predictions share a detector and lifting model. Their spread
is a robustness proxy, not physical accuracy or a calibrated uncertainty.
Index construction visits each inferred token once; no center scans all windows.
"""
import math

import numpy as np


CONSISTENCY_FEATURES = [
    "cross_window_count",
    "cross_window_z_median_m",
    "cross_window_z_iqr_m",
    "cross_window_z_mad_m",
    "cross_window_z_range_m",
    "cross_window_xyz_median_distance_m",
    "cross_window_height_sign_agreement",
    "cross_window_motion_support_count",
    "cross_window_left_slope_iqr_m_s",
    "cross_window_right_slope_iqr_m_s",
    "cross_window_slope_change_median_m_s",
    "cross_window_valley_fraction",
]


def build_frame_evidence(windows):
    """Index native frame -> estimates from every inferred containing window.

Only raw geometry, native observation identity and PTS enter this function.
Motion is present only when that window contains two real observations on each
side of this frame. No padding, frame/FPS conversion or center-height gate.
"""
    indexed = {}
    centers = set()
    for window in windows:
        if window["status"] != "inferred":
            continue
        center = window["center_frame_id"]
        if center in centers:
            raise ValueError("Duplicate inferred window center")
        centers.add(center)
        frames = window["native_frames"]
        times = window["actual_times_seconds"]
        xy = window["native_xy"]
        xyz = window["legacy_world_xyz_m"]
        bottom = window["legacy_z_bottom_m"]
        n = len(frames)
        if (n < 5 or any(len(v) != n for v in (times, xy, xyz, bottom))
                or any(not isinstance(f, int) or isinstance(f, bool) or f < 0 for f in frames)
                or any(b <= a for a, b in zip(frames, frames[1:]))
                or any(b <= a for a, b in zip(times, times[1:]))
                or any(len(p) != 2 for p in xy) or any(len(p) != 3 for p in xyz)):
            raise ValueError("Malformed inferred native window")
        values = list(times) + list(bottom) + [v for p in xy + xyz for v in p]
        if not all(math.isfinite(v) for v in values):
            raise ValueError("Nonfinite inferred geometry")
        ci = window["center_token_index"]
        if (not 2 <= ci < n-2 or frames[ci] != center
                or abs(times[ci]-window["center_pts_seconds"]) > 1e-9
                or xy[ci] != window["center_xy"]
                or any(abs(t-times[ci]) > .16+1e-9 for t in times)):
            raise ValueError("Native center identity or temporal support mismatch")
        if any(abs(z-(point[2]-.02)) > 1e-6 for z, point in zip(bottom, xyz)):
            raise ValueError("Bottom height and world Z disagree")
        for i, frame in enumerate(frames):
            if frame not in indexed:
                indexed[frame] = {"native_pts_seconds": times[i], "native_xy": xy[i], "estimates": []}
            record = indexed[frame]
            if abs(record["native_pts_seconds"]-times[i]) > 1e-9 or record["native_xy"] != xy[i]:
                raise ValueError("The same native frame has inconsistent PTS or XY")
            left = right = valley = None
            if 2 <= i < n-2:
                left = (bottom[i]-bottom[i-2])/(times[i]-times[i-2])
                right = (bottom[i+2]-bottom[i])/(times[i+2]-times[i])
                valley = int(left < 0 < right and bottom[i] <= bottom[i-1]
                             and bottom[i] < bottom[i+1])
            record["estimates"].append((xyz[i], bottom[i], left, right, valley))
    return indexed


def summarize_frame(record):
    """Return the fixed 12 fields; absent repeat evidence remains missing."""
    estimates = record["estimates"]
    count = len(estimates)
    if not count:
        raise ValueError("A frame requires at least one inferred estimate")
    z = np.asarray([e[1] for e in estimates], dtype=np.float64)
    median = float(np.median(z))
    multi = count >= 2
    world = np.asarray([e[0] for e in estimates], dtype=np.float64)
    motion = [e for e in estimates if e[2] is not None]
    left = np.asarray([e[2] for e in motion], dtype=np.float64)
    right = np.asarray([e[3] for e in motion], dtype=np.float64)
    repeated_motion = len(motion) >= 2
    def iqr(values):
        q = np.quantile(values, [.25, .75], method="linear")
        return float(q[1]-q[0])
    values = [
        count,
        median,
        iqr(z) if multi else None,
        float(np.median(np.abs(z-median))) if multi else None,
        float(z.max()-z.min()) if multi else None,
        float(np.median(np.linalg.norm(world-np.median(world, axis=0), axis=1))) if multi else None,
        float(max(np.count_nonzero(z >= 0), np.count_nonzero(z < 0))/count) if multi else None,
        len(motion),
        iqr(left) if repeated_motion else None,
        iqr(right) if repeated_motion else None,
        float(np.median(right-left)) if repeated_motion else None,
        float(sum(e[4] for e in motion)/len(motion)) if repeated_motion else None,
    ]
    return dict(zip(CONSISTENCY_FEATURES, values))


def features_for_centers(windows, centers):
    """One raw-token pass, then only each requested frame's indexed evidence."""
    indexed = build_frame_evidence(windows)
    return {frame: summarize_frame(indexed[frame]) for frame in centers}
