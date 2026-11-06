"""Single-decode native-time 3D evidence alongside the unchanged 2D detector.

add_frame receives native RGB frame f and, when present, the ball observation
whose already-native identity is f-1. No image is decoded here and no event is
selected here. Only geometry availability can become an unavailable mask;
execution and input faults are recorded on ``failure`` and re-raised.
"""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..reference_native_evidence_v001.evidence import (
    OBSERVATION_CONFIDENCE, PTS_NUMERIC_EPSILON, _complete_window, _integer,
    _number, _table_output, _xy, build_windows, reference_frames, validate_inputs,
)
from .registration_stream import RegistrationStream


class StreamingEvidence:
    def __init__(self, models, meta, pts, workers=16, reference_policy="repair"):
        if reference_policy not in ("strict", "repair"):
            raise ValueError("Unknown frozen reference policy")
        if type(workers) is not int or not 1 <= workers <= 16:
            raise ValueError("Registration workers must be an integer in [1, 16]")
        self.meta, self.pts, _, _ = validate_inputs(meta, pts, [], [])
        self.models, self.workers, self.reference_policy = models, workers, reference_policy
        self.started = time.perf_counter()
        self.width, self.height = self.meta["width"], self.meta["height"]
        self.count = self.meta["frame_count"]
        self.requests = reference_frames(self.count)
        self.grays, self.references, self.observed = {}, {}, {}
        self.qualified, self.qualified_offered = [], 0
        self.decoded = 0
        self.chosen = self.registration = None
        self.reference = dict(status="not_attempted", reason="awaiting_stream_frames",
            requests=[dict(frame_id=f, pts_seconds=self.pts[f], status="not_attempted",
                           reason="not_selected_yet") for f in self.requests],
            attempts=[], selected_frame_id=None)
        self.timing = dict(frame_cache=0., table_reference=0., main_add_frame=0.)
        self.reference_available_at_input_frame = None
        self.first_submission_input_frame = None
        self.peak_reference_frames = self.peak_reference_bytes = 0
        self.peak_gray_frames = self.peak_gray_bytes = 0
        self.closed = self.finished = False
        self.failure = self.result = None
        cv2.setNumThreads(1)

    def _observation(self, row):
        fid = _integer(row["frame_id"], "observation frame")
        if fid >= self.count:
            raise ValueError("Out-of-range native observation")
        x, y = _xy(row, self.width, self.height)
        confidence = _number(row.get("conf", row.get("confidence")), "confidence")
        if not 0 <= confidence <= 1:
            raise ValueError("Confidence outside [0,1]")
        if "conf" in row and "confidence" in row and row["conf"] != row["confidence"]:
            raise ValueError("Conflicting confidence aliases")
        if "pts_seconds" in row and abs(_number(row["pts_seconds"], "observation PTS") - self.pts[fid]) > PTS_NUMERIC_EPSILON:
            raise ValueError("Observation PTS identity mismatch")
        return dict(frame_id=fid, x=x, y=y, conf=confidence, pts_seconds=self.pts[fid])

    def _record_failure(self, stage, error, input_frame_id=None):
        self.failure = dict(stage=stage, error_type=type(error).__name__, message=str(error),
                            input_frame_id=self.decoded - 1 if input_frame_id is None else input_frame_id,
                            decoded_frames=self.decoded, expected_frames=self.count)

    def _advance_reference(self, input_frame, force=False):
        if not self.qualified and not force:
            return
        while self.chosen is None and len(self.reference["attempts"]) < len(self.requests):
            request = self.reference["requests"][len(self.reference["attempts"])]
            frame_id = request["frame_id"]
            if frame_id not in self.references:
                break
            started = time.perf_counter()
            try:
                row = _table_output(self.models.infer_table(self.references[frame_id]),
                                    self.width, self.height, self.reference_policy)
                attempt = dict(frame_id=frame_id, pts_seconds=self.pts[frame_id], **row)
                self.reference["attempts"].append(attempt)
                request.update(status="available" if row["geometry"]["usable"] else "unavailable",
                               reason=row["geometry"]["reason"])
                if row["geometry"]["usable"]:
                    self.chosen = attempt
                    self.reference_available_at_input_frame = input_frame
                    self.reference.update(status="available", reason="geometry_supported_not_calibrated",
                                          selected_frame_id=frame_id)
                    for other in self.reference["requests"]:
                        if other["status"] == "not_attempted":
                            other["reason"] = "earlier_fixed_reference_accepted"
                    self.references.clear()
            finally:
                self.timing["table_reference"] += time.perf_counter() - started
        if self.chosen is None:
            return
        if self.registration is None:
            self.registration = RegistrationStream(self.grays, self.chosen["frame_id"],
                self.chosen["keypoints_xy"], self.width, self.height, self.workers)
        frames = self.qualified[self.qualified_offered:]
        self.registration.offer(frames)
        self.qualified_offered = len(self.qualified)
        if frames and self.first_submission_input_frame is None:
            self.first_submission_input_frame = input_frame

    def add_frame(self, frame_id, rgb, observation=None):
        """Use decoded native frame f; observation is native f-1, never shifted."""
        if self.closed or self.finished:
            raise RuntimeError("Streaming evidence already closed or finished")
        started = time.perf_counter()
        fid = None
        try:
            fid = _integer(frame_id, "decoded frame")
            if fid != self.decoded or fid >= self.count:
                raise ValueError("Decoded frame identity/order/count mismatch")
            if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or
                    rgb.shape != (self.height, self.width, 3)):
                raise ValueError("Decoded RGB native shape/type mismatch")
            observed = self._observation(observation) if observation is not None else None
            if observed is not None and (fid == 0 or observed["frame_id"] != fid - 1):
                raise ValueError("Ball observation must be native input frame minus one")
            tick = time.perf_counter()
            self.grays[fid] = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540))
            if fid in self.requests and self.chosen is None:
                self.references[fid] = rgb.copy()
            self.peak_gray_frames = max(self.peak_gray_frames, len(self.grays))
            self.peak_gray_bytes = max(self.peak_gray_bytes, len(self.grays) * 960 * 540)
            self.peak_reference_frames = max(self.peak_reference_frames, len(self.references))
            self.peak_reference_bytes = max(self.peak_reference_bytes,
                                           len(self.references) * self.width * self.height * 3)
            self.timing["frame_cache"] += time.perf_counter() - tick
            self.decoded += 1
            if observed is not None:
                self.observed[observed["frame_id"]] = observed
                if observed["conf"] >= OBSERVATION_CONFIDENCE:
                    self.qualified.append(observed["frame_id"])
            self._advance_reference(fid)
        except BaseException as error:
            self._record_failure("add_frame", error, input_frame_id=fid)
            self.close()
            raise
        finally:
            self.timing["main_add_frame"] += time.perf_counter() - started

    def finish(self, observations, candidates=None):
        """Complete native windows for all confident centers unless explicitly supplied.

The final observations must exactly match add_frame's original detector stream.
Lifting uses the parent's unchanged PublicModels batch size (16 in this entry).
"""
        if self.closed or self.finished:
            raise RuntimeError("Streaming evidence already closed or finished")
        finish_started = time.perf_counter()
        try:
            if self.decoded != self.count:
                raise ValueError("Incomplete native RGB stream")
            normalized = [self._observation(row) for row in observations]
            if candidates is None:
                candidates = [dict(candidate_id=f"{self.meta['video_id']}:{row['frame_id']}", **row)
                              for row in normalized if row["conf"] >= OBSERVATION_CONFIDENCE]
            _, _, obs, centers = validate_inputs(self.meta, self.pts, normalized, candidates)
            expected = {fid: {k: value for k, value in row.items() if k != "pts_seconds"}
                        for fid, row in self.observed.items()}
            if obs != expected:
                raise ValueError("Final observations differ from the streamed native observations")
            windows, needed = build_windows(self.pts, obs, centers)
            self._advance_reference(self.count - 1, force=bool(centers))
            result = dict(schema="reference_native_evidence.video.v1",
                reference_policy=self.reference_policy, video_id=self.meta["video_id"], meta=self.meta,
                reference=self.reference, registration=[], windows=windows, timing_seconds=self.timing,
                evidence_semantics="inferred means finite model computation only; no geometric trust or event label asserted",
                spatial_transform=dict(raw_xyz_units="meters; author table-centered axes",
                    legacy_world_formula=["0.7625 - raw_y", "raw_x + 1.37", "raw_z - 0.76"],
                    legacy_bottom_formula="legacy_world_z - 0.02", applied_to_event_selection=False),
                image_identity=dict(frame_count=self.decoded, rgb_sequence_sha256=None, source_frames=[],
                    media_sha256=self.meta["media_sha256"], pixel_audit_enabled=False,
                    rgb_hash_definition="Pixel audit disabled explicitly for runtime; no pixel digest asserted"),
                resource_policy=dict(registration_workers=self.workers, cv_threads=1, torch_threads=2,
                    retain_all_rgb=False, additional_decode_passes=0, rgb_source="official native frame callback",
                    retained_gray_frames=self.peak_gray_frames, retained_gray_bytes=self.peak_gray_bytes,
                    retained_reference_rgb_frames=self.peak_reference_frames,
                    retained_reference_rgb_bytes=self.peak_reference_bytes,
                    per_video_caches_released=False, diagnostic_json_audit=False,
                    gray_cache_policy="one 960x540 uint8 image per received native frame; released at finish/close"))
            self.result = result
            if self.chosen is None:
                reason = "no_usable_table_reference" if centers else "no_candidates"
                self.reference.update(status="unavailable" if centers else "not_attempted", reason=reason)
                for window in windows:
                    window.update(status="unavailable", reason="no_usable_table_reference")
                result["registration"] = [dict(frame_id=f, pts_seconds=self.pts[f], status="not_attempted",
                    reason="no_usable_table_reference") for f in sorted(needed)]
                self.timing["registration"] = self.timing["lifting"] = 0.
                stream_metrics = dict(workers=self.workers, pending_limit=2*self.workers,
                    maximum_pending=0, maximum_live_threads=0, threads_created=0,
                    completed_frames=0, worker_threads_joined=True, finish_wait_sec=0.)
            else:
                # Confident observations were submitted while decoding/2D ran.
                rows, stream_metrics = self.registration.finish()
                by_frame = {row["frame_id"]: row for row in rows}
                if len(by_frame) != len(rows) or not (needed | {self.chosen["frame_id"]}) <= set(by_frame):
                    raise RuntimeError("Registration output identity/count mismatch")
                # Explicit subsets may not need every eagerly registered frame.
                result["registration"] = [dict(by_frame[f], pts_seconds=self.pts[f])
                    for f in sorted(needed | {self.chosen["frame_id"]})]
                self.timing["registration"] = stream_metrics["registration_lifetime_sec"]
                ready, ready_rows = [], []
                for window in windows:
                    packed = _complete_window(window, self.pts, obs, by_frame)
                    if packed is not None:
                        ready.append(packed)
                        ready_rows.append(window)
                effective = self.chosen["effective_visibility"]
                self.reference["lifting_input"] = dict(selected_frame_id=self.chosen["frame_id"],
                    keypoints_xy=self.chosen["keypoints_xy"], raw_visibility=self.chosen["visibility"],
                    effective_visibility=effective, branch=self.chosen["branch"], policy=self.reference_policy,
                    windows_submitted=len(ready), consumer="PublicModels.predict_positions/pack_windows")
                tick = time.perf_counter()
                outputs = self.models.predict_positions(ready, self.chosen["keypoints_xy"], effective,
                    self.width, self.height) if ready else []
                self.timing["lifting"] = time.perf_counter() - tick
                if len(outputs) != len(ready):
                    raise RuntimeError("Lifting output window count mismatch")
                for window, xyz in zip(ready_rows, outputs):
                    xyz = np.asarray(xyz)
                    if xyz.shape != (len(window["native_frames"]), 3) or not np.isfinite(xyz).all():
                        raise RuntimeError("Invalid/nonfinite XYZ window output")
                    world = np.stack([.7625-xyz[:, 1], xyz[:, 0]+1.37, xyz[:, 2]-.76], axis=-1)
                    window.update(status="inferred", reason="finite_model_output", model_available=True,
                        raw_xyz_m=xyz.tolist(), legacy_world_xyz_m=world.tolist(),
                        legacy_z_bottom_m=(world[:, 2]-.02).tolist())
            result["stream_metrics"] = dict(stream_metrics,
                reference_available_at_input_frame=self.reference_available_at_input_frame,
                first_submission_input_frame=self.first_submission_input_frame,
                timing_scope="Registration lifetime/worker sums overlap 2D and decode; not additive FPS")
            result["timing_scope"] = (
                "frame_cache/table_reference/main_add_frame are callback costs; registration and extract_total_wall "
                "are overlapping lifecycle spans; lifting and finish_wall are EOF costs; no independent FPS")
            result["counts"] = dict(candidates=len(windows), reference_model_calls=len(self.reference["attempts"]),
                registration_attempts=sum(row["status"] != "not_attempted" for row in result["registration"]),
                registration_accepted=sum(row["status"] == "accepted" for row in result["registration"]),
                inferred_windows=sum(w["status"] == "inferred" for w in windows),
                unavailable_windows=sum(w["status"] == "unavailable" for w in windows))
            self.finished = True
            return result
        except BaseException as error:
            self._record_failure("finish", error)
            raise
        finally:
            self.close()
            self.timing["finish_wall"] = time.perf_counter() - finish_started
            self.timing["extract_total_wall"] = time.perf_counter() - self.started

    def close(self):
        """Idempotent abort/EOF cleanup; all finite running registration jobs join."""
        if self.closed:
            return
        try:
            if self.registration is not None:
                self.registration.close()
        finally:
            self.grays.clear()
            self.references.clear()
            self.observed.clear()
            self.qualified.clear()
            self.closed = True
            if self.result is not None:
                self.result["resource_policy"]["per_video_caches_released"] = True
