"""Keep native image identity and describe geometry; never decide event output."""
import time

import cv2
import numpy as np

from ..reference_native_evidence_v001.reference_repair.geometry import evaluate_reference
from ..spatial_event_context_v001.features import _project, TABLE_HALF_LENGTH_M, TABLE_HALF_WIDTH_M
from .models import BATCH_SIZE


class FrameCache:
    def __init__(self, video_meta, resolution):
        self.video_id = video_meta.video_id
        self.width, self.height = video_meta.width, video_meta.height
        self.frame_count = video_meta.n_frames
        self.resolution = tuple(resolution)
        self.frames = {}
        self.previous = None
        self.seen = 0
        self.cached_bytes = 0
        self.peak_cached_bytes = 0
        self.peak_owned_image_bytes = 0
        self.resize_seconds = 0.
        self.copy_seconds = 0.

    def capture(self, rgb, frame_id, pts_seconds, observation):
        if frame_id != self.seen or rgb.dtype != np.uint8 or rgb.shape != (self.height, self.width, 3):
            raise ValueError("Unexpected official RGB identity, order or shape")
        if observation["input_frame"] != frame_id or observation["input_pts_seconds"] != pts_seconds:
            raise ValueError("RGB and observation input identities differ")
        if frame_id == 0:
            if not observation["center_is_padding"] or observation["native_frame"] is not None:
                raise ValueError("The first detector center must be padding")
        else:
            if (self.previous is None or self.previous[0] != frame_id-1 or
                    observation["center_is_padding"] or observation["native_frame"] != frame_id-1 or
                    observation["native_pts_seconds"] != self.previous[1]):
                raise ValueError("Native f-1 RGB and ball center are misaligned")
            if observation["detection"] is not None:
                started = time.perf_counter()
                resized = cv2.resize(self.previous[2], self.resolution)
                self.resize_seconds += time.perf_counter()-started
                native = frame_id-1
                self.frames[native] = dict(frame_id=native, pts_seconds=self.previous[1], rgb=resized,
                                          observation=dict(observation["detection"]))
                self.cached_bytes += resized.nbytes
                self.peak_cached_bytes = max(self.peak_cached_bytes, self.cached_bytes)
        started = time.perf_counter()
        retained = rgb.copy(order="C")
        self.copy_seconds += time.perf_counter()-started
        previous_bytes = 0 if self.previous is None else self.previous[2].nbytes
        self.peak_owned_image_bytes = max(self.peak_owned_image_bytes,
                                          self.cached_bytes + previous_bytes + retained.nbytes)
        self.previous = (frame_id, pts_seconds, retained)
        self.seen += 1

    def receipt(self):
        return dict(input_frames_seen=self.seen, cached_frames=len(self.frames),
                    cached_bytes=self.cached_bytes, peak_cached_bytes=self.peak_cached_bytes,
                    previous_rgb_bytes=0 if self.previous is None else self.previous[2].nbytes,
                    peak_owned_image_bytes=self.peak_owned_image_bytes,
                    resized_native_frames=sorted(self.frames), table_input_resolution=list(self.resolution),
                    memory_scope="Owned uint8 image buffers, including transient previous/current copies; excludes model/decoder/allocator memory")

    def clear(self):
        self.frames.clear()
        self.previous = None
        self.cached_bytes = 0


def requested_events(dense_events, window_events):
    """Target selected branch frames, including those removed by final union."""
    requests = {}
    for branch, events in (("dense_context", dense_events), ("original_window", window_events)):
        for event in events:
            fid = event["frame_id"]
            identity = (event["pts_seconds"], event["x"], event["y"])
            if fid in requests:
                if requests[fid]["identity"] != identity:
                    raise ValueError("Branches disagree about the same native ball observation")
                requests[fid]["branches"].append(branch)
            else:
                requests[fid] = dict(frame_id=fid, identity=identity, branches=[branch])
    return [requests[fid] for fid in sorted(requests)]


def current_geometry(raw, xy, width, height):
    points, visible = np.asarray(raw["keypoints_xy"], dtype=float), np.asarray(raw["visibility"])
    peak = np.asarray(raw["raw_peak"], dtype=float)
    if peak.shape != (13,) or not np.isfinite(peak).all():
        raise ValueError("Invalid raw table peak evidence")
    assessment = evaluate_reference(points, visible, width=width, height=height)
    strict_geometry = assessment["strict_geometry"]
    quality = dict(strict_geometry, usable=assessment["usable"], reason=assessment["reason"])
    diagnostics = {key: assessment[key] for key in ("support_groups", "inlier_ids", "outlier_ids",
        "excluded_planar_ids", "unobserved_planar_ids", "homography_refit", "nonplanar_ids_unchanged",
        "physical_accuracy_verified")}
    result = dict(quality=quality, strict_geometry=strict_geometry, branch=assessment["branch"],
                  effective_visibility=assessment["effective_visibility"], repair_diagnostics=diagnostics,
                  status="unavailable", reason=quality["reason"], ball_relative=None)
    if quality["usable"]:
        on_plane = _project(np.linalg.inv(np.asarray(strict_geometry["H_plane_to_image"], dtype=float)), xy)
        if on_plane is None:
            result["reason"] = "table_plane_horizon"
        else:
            u, v = on_plane / [TABLE_HALF_LENGTH_M, TABLE_HALF_WIDTH_M]
            margin = min(1-abs(u), 1-abs(v))
            distance = cv2.pointPolygonTest(points[[0, 1, 5, 4]].astype(np.float32),
                                            (float(xy[0]), float(xy[1])), True)
            result.update(status="available", reason=quality["reason"],
                          ball_relative=dict(table_ray_xy_m=on_plane.tolist(), table_ray_u=float(u),
                              table_ray_v=float(v), table_ray_edge_margin=float(margin),
                              inside_table_plane_bounds=bool(margin >= 0.),
                              signed_image_boundary_distance_px=float(distance),
                              signed_image_boundary_distance_height_fraction=float(distance/height),
                              coordinate_meaning="Image-ray intersection with the table plane, not ball XYZ or proof of contact"))
    return result


def collect_evidence(cache, model, dense_events, window_events, final_events):
    requests = requested_events(dense_events, window_events)
    selected = {event["frame_id"] for event in final_events}
    evidence, geometry_seconds = [], 0.
    for offset in range(0, len(requests), BATCH_SIZE):
        batch = requests[offset:offset+BATCH_SIZE]
        cached = []
        for request in batch:
            fid = request["frame_id"]
            if fid not in cache.frames:
                raise ValueError("Selected event lacks its original cached native RGB")
            row = cache.frames[fid]
            if (row["pts_seconds"], row["observation"]["x"], row["observation"]["y"]) != request["identity"]:
                raise ValueError("Cached RGB/ball identity differs from the selected event")
            cached.append(row)
        raw_batch = model.infer_batch([row["rgb"] for row in cached], cache.width, cache.height)
        if len(raw_batch) != len(batch):
            raise ValueError("Table batch did not return one record per requested frame")
        for request, raw in zip(batch, raw_batch):
            pts, x, y = request["identity"]
            started = time.perf_counter()
            geometry = current_geometry(raw, [x, y], cache.width, cache.height)
            geometry_seconds += time.perf_counter()-started
            evidence.append(dict(frame_id=request["frame_id"], native_frame=request["frame_id"],
                                 pts_seconds=pts, native_pts_seconds=pts, width=cache.width, height=cache.height,
                                 ball_xy=[x, y], branches=request["branches"],
                                 selected_by_original_union=request["frame_id"] in selected, **raw, **geometry))
    return dict(requested_table_frames=[request["frame_id"] for request in requests],
                table_evidence=evidence, geometry_seconds=geometry_seconds)
