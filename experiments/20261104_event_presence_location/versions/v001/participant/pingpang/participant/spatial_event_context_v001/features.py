"""Pure features from clean table/registration/lifting evidence, with no labels.

The table homography projects an image ray onto the table plane. Its result is
not an observed 3D ball position. Finite lifting output likewise does not prove
physical accuracy. Unavailable features are zero with mask=0; no candidate is
removed here. Time derivatives use native seconds, never an assumed frame rate.
"""
from __future__ import annotations

import math
import numpy as np

MAX_CONNECTED_GAP_SECONDS = .08
TIME_EPS = 1e-9
TABLE_HALF_LENGTH_M = 1.37
TABLE_HALF_WIDTH_M = .7625
LEGACY_BOTTOM_OFFSET_M = .78

FEATURE_NAMES = (
    "reference_available", "reference_repaired", "registration_available",
    "table_ray_u", "table_ray_v", "table_ray_edge_margin",
    "table_support_fraction", "table_residual_limit_ratio",
    "registration_error_height_fraction", "model_computed",
    "model_center_x_normalized", "model_center_y_normalized",
    "model_bottom_center_m", "model_bottom_min_m", "model_center_above_min_m",
    "model_pre_slope_mps", "model_post_slope_mps", "model_slope_change_mps",
    "model_center_valley_depth_m", "model_left_span_seconds",
    "model_right_span_seconds", "model_segment_max_gap_seconds",
    "model_window_has_large_gap",
)
FEATURE_UNITS = (
    "boolean", "boolean", "boolean", "table_half_length", "table_half_width",
    "normalized_edge_margin", "fraction", "residual/limit", "image_height",
    "boolean", "table_half_length", "table_half_width", "m", "m", "m",
    "m/s", "m/s", "m/s", "m", "s", "s", "s", "boolean",
)
SOURCE_NAMES = ("source_p1_precooldown", "source_p1_emitted", "source_e03",
                "source_localization", "source_3d")


def _matrix(value):
    matrix = np.asarray(value, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
        raise ValueError("Expected a finite 3x3 native coordinate transform")
    return matrix


def _project(matrix, xy):
    p = matrix @ np.array([*xy, 1.], dtype=np.float64)
    if not np.isfinite(p).all():
        raise ValueError("Nonfinite spatial projection")
    # A ray at the plane horizon has no finite plane intersection. This is
    # geometric unavailability, not an invented large or clipped coordinate.
    if abs(p[2]) <= 1e-12:
        return None
    return p[:2] / p[2]


def source_features(candidate, *, p1_emitted=None):
    """Observation-derived priors only; do not infer emitted P1 from pool order.

    P1's pre-cooldown stream and its emitted stream are different sets. A caller
    which has the fixed emitted stream can pass membership explicitly. None
    means unknown and produces mask=0, rather than pretending nonmembership.
    """
    sources = set(candidate.get("sources", ()))
    if p1_emitted is not None and type(p1_emitted) is not bool:
        raise ValueError("P1 emitted membership must be bool or None")
    values = [float("p1_precooldown" in sources), float(bool(p1_emitted)),
              float("e03_R12" in sources), float("localization_support" in sources),
              float("spatial_3d_valley" in sources)]
    return dict(names=list(SOURCE_NAMES), values=values,
                masks=[1, int(p1_emitted is not None), 1, 1, 1])


class SpatialEvidence:
    """Index one video once; reuse ``extract`` for all of its candidates."""

    def __init__(self, video_evidence):
        self.evidence = video_evidence
        self.video_id = video_evidence["video_id"]
        self.meta = video_evidence["meta"]
        reference = video_evidence["reference"]
        selected = reference.get("selected_frame_id")
        self.reference = next((row for row in reference["attempts"]
                               if row["frame_id"] == selected), None)
        self.reference_available = reference["status"] == "available"
        self.inverse_plane = None
        if self.reference_available:
            if self.reference is None or not self.reference["geometry"]["usable"]:
                raise ValueError("Available reference lacks its accepted geometry")
            self.inverse_plane = np.linalg.inv(_matrix(self.reference["geometry"]["H_plane_to_image"]))
        self.registrations = {row["frame_id"]: row for row in video_evidence["registration"]}
        self.windows = {row["candidate_id"]: row for row in video_evidence["windows"]}
        if (len(self.registrations) != len(video_evidence["registration"]) or
                len(self.windows) != len(video_evidence["windows"])):
            raise ValueError("Duplicate evidence identity")

    def extract(self, candidate):
        frame = candidate["native_frame"]
        timestamp = candidate["native_pts_seconds"]
        center = candidate["center_observation"]
        xy = [center["x"], center["y"]]
        if (candidate["candidate_id"] != f"{self.video_id}:{frame}" or
                not all(math.isfinite(float(x)) for x in [timestamp, *xy])):
            raise ValueError("Candidate identity/coordinates differ from spatial video")
        values = {name: 0. for name in FEATURE_NAMES}
        masks = {name: 0 for name in FEATURE_NAMES}

        def put(name, value):
            if not math.isfinite(float(value)):
                raise ValueError("Nonfinite spatial feature: " + name)
            values[name], masks[name] = float(value), 1

        registration = self.registrations.get(frame)
        registered = registration is not None and registration["status"] == "accepted"
        put("reference_available", self.reference_available)
        put("registration_available", registered)
        window = self.windows.get(candidate["candidate_id"])
        computed = window is not None and window["status"] == "inferred"
        put("model_computed", computed)
        if window is not None:
            if (window["center_frame_id"] != frame or
                    abs(window["center_pts_seconds"] - timestamp) > TIME_EPS or
                    window["center_xy"] != xy):
                raise ValueError("Candidate differs from exact native spatial center")
        if registration is not None and abs(registration["pts_seconds"] - timestamp) > TIME_EPS:
            raise ValueError("Registration/native clock identity differs")
        if self.reference_available:
            put("reference_repaired", self.reference["branch"] == "repair")
            geometry = self.reference["geometry"]
            extras = geometry.get("extra_ids", [])
            residuals = geometry.get("extra_residuals_px", [])
            limit = geometry.get("limit_px")
            if extras and len(extras) == len(residuals) and limit is not None and limit > 0:
                kept = [r for r in residuals if r <= limit]
                put("table_support_fraction", len(kept) / len(extras))
                if kept:
                    put("table_residual_limit_ratio", max(kept) / limit)
            if registered:
                in_reference = _project(_matrix(registration["H_source_to_reference"]), xy)
                on_plane = _project(self.inverse_plane, in_reference) if in_reference is not None else None
                if on_plane is not None:
                    u, v = on_plane / [TABLE_HALF_LENGTH_M, TABLE_HALF_WIDTH_M]
                    put("table_ray_u", u)
                    put("table_ray_v", v)
                    put("table_ray_edge_margin", min(1 - abs(u), 1 - abs(v)))
        if registered:
            error = registration.get("stats", {}).get("holdout_median_px")
            if error is not None:
                put("registration_error_height_fraction", error / self.meta["height"])
            elif registration.get("reason") == "reference_identity":
                put("registration_error_height_fraction", 0.)

        used_frames = []
        if computed:
            frames = window["native_frames"]
            times = np.asarray(window["actual_times_seconds"], dtype=np.float64)
            xyz = np.asarray(window["raw_xyz_m"], dtype=np.float64)
            c = window["center_token_index"]
            if (times.shape != (len(frames),) or xyz.shape != (len(frames), 3) or
                    not np.isfinite(times).all() or not np.isfinite(xyz).all() or
                    not 0 <= c < len(frames) or frames[c] != frame or
                    abs(times[c] - timestamp) > TIME_EPS or
                    window["native_xy"][c] != xy or np.any(np.diff(times) <= 0)):
                raise ValueError("Lifting window/native center identity differs")
            gaps = np.diff(times)
            put("model_window_has_large_gap", np.any(gaps > MAX_CONNECTED_GAP_SECONDS + TIME_EPS))
            left, right = c, c
            while left > 0 and gaps[left - 1] <= MAX_CONNECTED_GAP_SECONDS + TIME_EPS:
                left -= 1
            while right + 1 < len(frames) and gaps[right] <= MAX_CONNECTED_GAP_SECONDS + TIME_EPS:
                right += 1
            used_frames = frames[left:right + 1]
            z = xyz[:, 2] - LEGACY_BOTTOM_OFFSET_M
            put("model_center_x_normalized", xyz[c, 0] / TABLE_HALF_LENGTH_M)
            put("model_center_y_normalized", xyz[c, 1] / TABLE_HALF_WIDTH_M)
            put("model_bottom_center_m", z[c])
            put("model_bottom_min_m", min(z[left:right + 1]))
            put("model_center_above_min_m", z[c] - min(z[left:right + 1]))
            put("model_left_span_seconds", times[c] - times[left])
            put("model_right_span_seconds", times[right] - times[c])
            if right > left:
                put("model_segment_max_gap_seconds", max(gaps[left:right]))
            # Independent one-sided least-squares slopes use only the center's
            # connected portion. Missing support masks that side, not all 3D.
            slopes = []
            for name, lo, hi in (("model_pre_slope_mps", left, c),
                                 ("model_post_slope_mps", c, right)):
                slope = None
                if hi > lo:
                    t = times[lo:hi + 1] - times[c]
                    heights = z[lo:hi + 1]
                    dt, dz = t - t.mean(), heights - heights.mean()
                    slope = float(np.dot(dt, dz) / np.dot(dt, dt))
                    put(name, slope)
                slopes.append(slope)
            if all(s is not None for s in slopes):
                put("model_slope_change_mps", slopes[1] - slopes[0])
                # Positive only when center is below its nearest valid neighbors.
                put("model_center_valley_depth_m", min(z[c - 1], z[c + 1]) - z[c])
        return dict(names=list(FEATURE_NAMES), units=list(FEATURE_UNITS),
                    values=[values[n] for n in FEATURE_NAMES], masks=[masks[n] for n in FEATURE_NAMES],
                    provenance=dict(video_id=self.video_id, candidate_id=candidate["candidate_id"],
                        reference_frame_id=self.evidence["reference"].get("selected_frame_id"),
                        table_coordinates="image_ray_intersection_with_table_plane_not_ball_xyz",
                        model_status=window["status"] if window is not None else "not_collected",
                        model_physical_accuracy_verified=False, model_connected_native_frames=used_frames,
                        gap_limit_seconds=MAX_CONNECTED_GAP_SECONDS, native_frame_offset_applied=0,
                        missing_values_masked=True, candidate_veto_applied=False))


def extract_spatial(candidate, video_evidence):
    """Extract one row. Pass a SpatialEvidence instance to reuse the video index."""
    index = video_evidence if isinstance(video_evidence, SpatialEvidence) else SpatialEvidence(video_evidence)
    return index.extract(candidate)
