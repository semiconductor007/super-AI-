"""Native-time evidence extraction; never produces an event prediction.

The complete one-pass RGB iterator is validated before the first model call.
Ordinary missing geometry/context returns an explicit unavailable row. Execution
faults (including OOM and nonfinite model output) propagate to the batch runner.
"""
from __future__ import annotations

import bisect
import hashlib
import json
import math
import numbers
import time

import cv2
import numpy as np

from . import geometry
from .reference_repair.geometry import evaluate_reference

WINDOW_SIDE_SECONDS = .16
OBSERVATION_CONFIDENCE = .75
PTS_NUMERIC_EPSILON = 1e-9
MINIMUM_SIDE_OBSERVATIONS = 2
MINIMUM_OBSERVATIONS = 5


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"Invalid {name}")
    return int(value)


def _number(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(value):
        raise ValueError(f"Invalid finite {name}")
    return float(value)


def _xy(row, width, height):
    x, y = _number(row["x"], "x"), _number(row["y"], "y")
    if not (0 <= x < width and 0 <= y < height):
        raise ValueError("Observation outside native image dimensions")
    return x, y


def validate_inputs(meta, native_pts, observations, candidates):
    """Validate already-native observations. This function never shifts IDs."""
    width, height = _integer(meta["width"], "width", 1), _integer(meta["height"], "height", 1)
    count = _integer(meta["frame_count"], "frame_count", 1)
    video = meta["video_id"]
    sha = meta["media_sha256"]
    if (not isinstance(video, str) or not video or any(c in video for c in "/\\:") or
            not isinstance(sha, str) or len(sha) != 64 or
            any(c not in "0123456789abcdef" for c in sha)):
        raise ValueError("Invalid video or media identity")
    if len(native_pts) != count:
        raise ValueError("Native PTS/frame count mismatch")
    pts = [_number(t, "native PTS") for t in native_pts]
    if any(b <= a for a, b in zip(pts, pts[1:])):
        raise ValueError("Native PTS must be strictly increasing")
    obs = {}
    for row in observations:
        fid = _integer(row["frame_id"], "observation frame")
        if fid >= count or fid in obs:
            raise ValueError("Out-of-range or duplicate native observation")
        x, y = _xy(row, width, height)
        confidence = _number(row["conf"], "confidence")
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence outside [0,1]")
        if "pts_seconds" in row and abs(_number(row["pts_seconds"], "observation PTS") - pts[fid]) > PTS_NUMERIC_EPSILON:
            raise ValueError("Observation PTS identity mismatch")
        obs[fid] = dict(frame_id=fid, x=x, y=y, conf=confidence)
    selected, seen = [], set()
    for row in candidates:
        fid = _integer(row["frame_id"], "candidate frame")
        if fid >= count or fid in seen:
            raise ValueError("Out-of-range or duplicate candidate center")
        if row["candidate_id"] != f"{video}:{fid}":
            raise ValueError("Candidate identity does not match video/native frame")
        x, y = _xy(row, width, height)
        if fid in obs and (x != obs[fid]["x"] or y != obs[fid]["y"]):
            raise ValueError("Candidate center XY differs from the exact native observation")
        if "conf" in row:
            confidence = _number(row["conf"], "candidate confidence")
            if fid in obs and confidence != obs[fid]["conf"]:
                raise ValueError("Candidate confidence identity mismatch")
        if "pts_seconds" in row and abs(_number(row["pts_seconds"], "candidate PTS") - pts[fid]) > PTS_NUMERIC_EPSILON:
            raise ValueError("Candidate PTS identity mismatch")
        seen.add(fid)
        selected.append(dict(candidate_id=row["candidate_id"], frame_id=fid, x=x, y=y))
    return dict(video_id=video, width=width, height=height, frame_count=count, media_sha256=sha), pts, obs, selected


def reference_frames(frame_count):
    return list(dict.fromkeys([frame_count // 2, frame_count // 4, 3 * frame_count // 4,
                               0, frame_count - 1]))


def build_windows(pts, observations, candidates):
    """One diagnostic row per candidate, including absent/low-confidence centers."""
    windows = []
    needed = set()
    for candidate in candidates:
        fid = candidate["frame_id"]
        center_time = pts[fid]
        low = bisect.bisect_left(pts, center_time - WINDOW_SIDE_SECONDS - PTS_NUMERIC_EPSILON)
        high = bisect.bisect_right(pts, center_time + WINDOW_SIDE_SECONDS + PTS_NUMERIC_EPSILON)
        axis = list(range(low, high))
        observed = [f in observations for f in axis]
        confident = [f in observations and observations[f]["conf"] >= OBSERVATION_CONFIDENCE for f in axis]
        qualified = [f for f, keep in zip(axis, confident) if keep]
        observation_gaps = [pts[b] - pts[a] for a, b in zip(qualified, qualified[1:])]
        needed.update(qualified)
        windows.append(dict(
            candidate_id=candidate["candidate_id"], center_frame_id=fid,
            center_pts_seconds=center_time, center_xy=[candidate["x"], candidate["y"]],
            status="not_attempted", reason="awaiting_reference", axis_frame_ids=axis,
            axis_pts_seconds=[pts[f] for f in axis], observed_mask=observed,
            confidence_mask=confident, registration_mask=[None] * len(axis),
            native_frames=[], actual_times_seconds=[], native_xy=[], registered_xy=[],
            raw_xyz_m=None, legacy_world_xyz_m=None, legacy_z_bottom_m=None,
            model_available=False,
            quality=dict(qualified_observation_frame_ids=qualified,
                         qualified_observation_gap_seconds=observation_gaps,
                         qualified_observation_max_gap_seconds=max(observation_gaps) if observation_gaps else None,
                         missing_native_frame_ids=[f for f in axis if f not in observations],
                         low_confidence_frame_ids=[f for f in axis if f in observations and observations[f]["conf"] < OBSERVATION_CONFIDENCE],
                         gap_rejection_applied=False, max_gap_seconds=None,
                         left_count=0, right_count=0, contiguous_native_observations=None)))
    return windows, needed


def _table_output(row, width, height, reference_policy="strict"):
    xy = np.asarray(row["keypoints_xy"], dtype=float)
    visibility = np.asarray(row["visibility"])
    peak = np.asarray(row["raw_peak"], dtype=float)
    if peak.shape != (13,) or not np.isfinite(peak).all():
        raise RuntimeError("Invalid/nonfinite table peak output")
    quality = geometry.reference_quality(xy, visibility, width, height)
    if reference_policy not in ("strict", "repair"):
        raise ValueError("Unknown frozen reference policy")
    repair = evaluate_reference(xy, visibility, width=width, height=height) if reference_policy == "repair" else None
    if repair is not None and repair["strict_geometry"] != quality:
        raise RuntimeError("Copied strict geometry disagrees")
    effective = repair["effective_visibility"] if repair is not None else visibility.astype(int).tolist()
    selected_quality = quality if repair is None or repair["branch"] == "strict" else {
        **quality, "usable": repair["usable"], "reason": repair["reason"]}
    return dict(keypoints_xy=xy.tolist(), visibility=visibility.astype(int).tolist(),
                raw_peak=peak.tolist(), geometry=selected_quality,
                strict_geometry=quality, reference_policy=reference_policy,
                branch=repair["branch"] if repair else "strict",
                effective_visibility=effective, repair_diagnostics=repair)


def _complete_window(window, pts, observations, registration):
    axis = window["axis_frame_ids"]
    window["registration_mask"] = [
        registration[f]["status"] == "accepted" if f in registration else None for f in axis]
    frames = [f for f in window["quality"]["qualified_observation_frame_ids"]
              if f in registration and registration[f]["status"] == "accepted"]
    times = [pts[f] for f in frames]
    fid = window["center_frame_id"]
    window["native_frames"] = frames
    window["actual_times_seconds"] = times
    window["native_xy"] = [[observations[f]["x"], observations[f]["y"]] for f in frames]
    window["registered_xy"] = [
        (np.asarray(registration[f]["H_source_to_reference"], dtype=float) @
         np.array([observations[f]["x"], observations[f]["y"], 1.]))[:2].tolist()
        for f in frames]
    if not np.isfinite(np.asarray(window["registered_xy"], dtype=float)).all():
        raise RuntimeError("Nonfinite registered ball coordinates")
    left = sum(f < fid for f in frames)
    right = sum(f > fid for f in frames)
    gaps = [b-a for a, b in zip(times, times[1:])]
    q = window["quality"]
    q.update(left_count=left, right_count=right, max_gap_seconds=max(gaps) if gaps else None,
             gap_seconds=gaps, contiguous_native_observations=all(b-a == 1 for a, b in zip(frames, frames[1:])),
             left_support_seconds=[pts[fid]-pts[f] for f in frames if f < fid],
             right_support_seconds=[pts[f]-pts[fid] for f in frames if f > fid],
             missing_native_frame_ids=[f for f in axis if f not in observations],
             low_confidence_frame_ids=[f for f in axis if f in observations and observations[f]["conf"] < OBSERVATION_CONFIDENCE],
             unavailable_registration_frame_ids=[f for f in q["qualified_observation_frame_ids"] if f not in frames])
    reason = None
    if fid not in observations:
        reason = "center_unobserved"
    elif observations[fid]["conf"] < OBSERVATION_CONFIDENCE:
        reason = "center_low_confidence"
    elif fid not in frames:
        reason = "center_registration_unavailable"
    elif (len(frames) < MINIMUM_OBSERVATIONS or left < MINIMUM_SIDE_OBSERVATIONS or
          right < MINIMUM_SIDE_OBSERVATIONS):
        reason = "insufficient_registered_context"
    if reason:
        window.update(status="unavailable", reason=reason)
        return None
    window["center_token_index"] = frames.index(fid)
    return {"xy": window["registered_xy"], "times": times}


def extract_video(*, meta, native_pts, observations, candidates, frames, models,
                  reference_policy="strict", pixel_audit=True, validate_json=True,
                  registration_workers=1):
    """Consume one original RGB stream and return table/registration/XYZ evidence.

frames: iterable of {frame_id, pts_seconds, rgb: uint8[H,W,3]}, in exact
native display order. Observation/candidate frame IDs must already be native.
The caller owns media-SHA verification, ID authorization and models lifetime.
Pixel hashes and the final diagnostic JSON serialization can be disabled by an
explicit runtime caller; native identity and numerical inference checks remain.
"""
    if reference_policy not in ("strict", "repair"):
        raise ValueError("Unknown frozen reference policy")
    start = time.perf_counter()
    meta, pts, obs, candidates = validate_inputs(meta, native_pts, observations, candidates)
    width, height, count = meta["width"], meta["height"], meta["frame_count"]
    requests = reference_frames(count)
    windows, needed = build_windows(pts, obs, candidates)
    keep_gray = needed | set(requests)
    grays, references, images = {}, {}, []
    rgb_sequence = hashlib.sha256() if pixel_audit else None
    cv2.setNumThreads(1)
    iterator = iter(frames)
    timing = {}
    result = dict(schema="reference_native_evidence.video.v1", reference_policy=reference_policy, video_id=meta["video_id"], meta=meta,
                  reference=dict(status="not_attempted", reason="awaiting_validated_frames",
                                 requests=[dict(frame_id=f, pts_seconds=pts[f], status="not_attempted",
                                                reason="not_selected_yet") for f in requests],
                                 attempts=[], selected_frame_id=None),
                  registration=[], windows=windows, timing_seconds=timing,
                  evidence_semantics="inferred means finite model computation only; no geometric trust or event label asserted",
                  spatial_transform=dict(raw_xyz_units="meters; author table-centered axes",
                                         legacy_world_formula=["0.7625 - raw_y", "raw_x + 1.37", "raw_z - 0.76"],
                                         legacy_bottom_formula="legacy_world_z - 0.02", applied_to_event_selection=False),
                  resource_policy=dict(registration_workers=registration_workers, cv_threads=1, torch_threads=2,
                                       retain_all_rgb=False, per_video_caches_released=False))
    try:
        stage = time.perf_counter()
        decoded = 0
        for expected, frame in enumerate(iterator):
            if expected >= count or _integer(frame["frame_id"], "decoded frame") != expected:
                raise ValueError("Decoded frame identity/order/count mismatch")
            actual_time = _number(frame["pts_seconds"], "decoded PTS")
            if abs(actual_time - pts[expected]) > PTS_NUMERIC_EPSILON:
                raise ValueError("Decoded PTS differs from native index")
            rgb = frame["rgb"]
            if not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.shape != (height, width, 3):
                raise ValueError("Decoded RGB native shape/type mismatch")
            if pixel_audit:
                raw_bytes = rgb.tobytes(order="C")
                rgb_sequence.update(raw_bytes)
            if expected in keep_gray:
                gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540))
                grays[expected] = gray
                if pixel_audit:
                    images.append(dict(frame_id=expected, pts_seconds=actual_time,
                                       rgb_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                                       gray_960x540_sha256=hashlib.sha256(gray.tobytes()).hexdigest()))
            if expected in requests:
                references[expected] = rgb.copy()
            decoded += 1
        if decoded != count:
            raise ValueError("Incomplete native RGB stream")
        timing["decode_validate_and_cache"] = time.perf_counter()-stage
        result["image_identity"] = dict(frame_count=decoded, rgb_sequence_sha256=rgb_sequence.hexdigest() if pixel_audit else None,
                                        source_frames=images, rgb_hash_definition="C-order uint8 RGB bytes; sequence is native frame order concatenation",
                                        media_sha256=meta["media_sha256"])
        if not pixel_audit:
            result["image_identity"].update(pixel_audit_enabled=False,
                rgb_hash_definition="Pixel audit disabled explicitly for runtime; no pixel digest asserted")
        result["resource_policy"].update(retained_gray_frames=len(grays),
                                          retained_gray_bytes=sum(x.nbytes for x in grays.values()),
                                          retained_reference_rgb_frames=len(references),
                                          retained_reference_rgb_bytes=sum(x.nbytes for x in references.values()))
        stage = time.perf_counter()
        chosen = None
        if candidates:
            for request in result["reference"]["requests"]:
                f = request["frame_id"]
                row = _table_output(models.infer_table(references[f]), width, height, reference_policy)
                attempt = dict(frame_id=f, pts_seconds=pts[f], **row)
                result["reference"]["attempts"].append(attempt)
                request.update(status="available" if row["geometry"]["usable"] else "unavailable",
                               reason=row["geometry"]["reason"])
                if row["geometry"]["usable"]:
                    chosen = attempt
                    break
        timing["table_reference"] = time.perf_counter()-stage
        if chosen is None:
            reason = "no_usable_table_reference" if candidates else "no_candidates"
            result["reference"].update(status="unavailable" if candidates else "not_attempted", reason=reason)
            for window in windows:
                window.update(status="unavailable", reason="no_usable_table_reference")
            result["registration"] = [dict(frame_id=f, pts_seconds=pts[f], status="not_attempted",
                                            reason="no_usable_table_reference") for f in sorted(needed)]
            timing["registration"] = timing["lifting"] = 0.
        else:
            reference = chosen["frame_id"]
            result["reference"].update(status="available", reason="geometry_supported_not_calibrated",
                                       selected_frame_id=reference)
            for request in result["reference"]["requests"]:
                if request["status"] == "not_attempted":
                    request["reason"] = "earlier_fixed_reference_accepted"
            stage = time.perf_counter()
            rows = geometry.register_frames(grays, reference, chosen["keypoints_xy"], width, height,
                                            needed, workers=registration_workers)
            timing["registration"] = time.perf_counter()-stage
            if {r["frame_id"] for r in rows} != needed | {reference} or len(rows) != len(needed | {reference}):
                raise RuntimeError("Registration output identity/count mismatch")
            for row in rows:
                row["pts_seconds"] = pts[row["frame_id"]]
            result["registration"] = rows
            by_frame = {row["frame_id"]: row for row in rows}
            ready, ready_rows = [], []
            for window in windows:
                packed = _complete_window(window, pts, obs, by_frame)
                if packed is not None:
                    ready.append(packed)
                    ready_rows.append(window)
            stage = time.perf_counter()
            # Explicitly wire the selected effective mask into the real public
            # pack_windows -> table-token third column -> dynamic attention mask.
            # Raw coordinates and raw visibility remain intact in the attempt.
            effective = chosen["effective_visibility"]
            result["reference"]["lifting_input"] = dict(
                selected_frame_id=reference, keypoints_xy=chosen["keypoints_xy"],
                raw_visibility=chosen["visibility"], effective_visibility=effective,
                branch=chosen["branch"], policy=reference_policy,
                windows_submitted=len(ready), consumer="PublicModels.predict_positions/pack_windows")
            outputs = models.predict_positions(ready, chosen["keypoints_xy"], effective, width, height) if ready else []
            timing["lifting"] = time.perf_counter()-stage
            if len(outputs) != len(ready):
                raise RuntimeError("Lifting output window count mismatch")
            for row, xyz in zip(ready_rows, outputs):
                xyz = np.asarray(xyz)
                if xyz.shape != (len(row["native_frames"]), 3) or not np.isfinite(xyz).all():
                    raise RuntimeError("Invalid/nonfinite XYZ window output")
                world = np.stack([.7625-xyz[:, 1], xyz[:, 0]+1.37, xyz[:, 2]-.76], axis=-1)
                row.update(status="inferred", reason="finite_model_output", model_available=True,
                           raw_xyz_m=xyz.tolist(), legacy_world_xyz_m=world.tolist(),
                           legacy_z_bottom_m=(world[:, 2]-.02).tolist())
        result["counts"] = dict(candidates=len(windows), reference_model_calls=len(result["reference"]["attempts"]),
                                registration_attempts=sum(r["status"] != "not_attempted" for r in result["registration"]),
                                registration_accepted=sum(r["status"] == "accepted" for r in result["registration"]),
                                inferred_windows=sum(w["status"] == "inferred" for w in windows),
                                unavailable_windows=sum(w["status"] == "unavailable" for w in windows))
        # Research-only serialization audit. All input/model/geometry finite and
        # shape checks above also execute in the lightweight runtime path.
        if validate_json:
            json.dumps(result, allow_nan=False)
        else:
            result["resource_policy"]["diagnostic_json_audit"] = False
        return result
    finally:
        grays.clear()
        references.clear()
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
        result["resource_policy"]["per_video_caches_released"] = True
        timing["extract_total_wall"] = time.perf_counter()-start
