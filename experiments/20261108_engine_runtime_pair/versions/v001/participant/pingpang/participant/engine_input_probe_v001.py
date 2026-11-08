"""Bounded observation of the unchanged MASKED_TABLE ball-input path.

Four public triplets only. Parent preparation, model choice and decoding remain
unchanged. Saved arrays and hashes add measured evidence overhead to runner FPS.
"""
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from .table_guard_v001.masked_solution import Solution as ParentSolution

CENTERS = {"v000001": 1, "v000019": 53, "v000047": 27, "v000085": 184}


def _array_record(array, path=None):
    """Read only; the hash covers C-order array bytes, not the NPY header."""
    value = np.asarray(array)
    digest = hashlib.sha256(value.tobytes(order="C")).hexdigest()
    result = dict(sha256=digest, shape=list(value.shape), dtype=value.dtype.str,
                  strides=list(value.strides), c_contiguous=bool(value.flags.c_contiguous),
                  nbytes=value.nbytes)
    if path is not None:
        np.save(path, value, allow_pickle=False)
        result["file"] = path.name
    return result


class Solution(ParentSolution):
    def prepare(self, context):
        result = super().prepare(context)  # Includes original model warmup.
        import cv2
        import torch
        self._probe_runtime = dict(torch_threads=torch.get_num_threads(),
            torch_interop_threads=torch.get_num_interop_threads(),
            cv2_threads=cv2.getNumThreads(), cv2_optimized=cv2.useOptimized())
        self._probe_root = Path(context.output_dir)/"diagnostics"/"engine_input_probe_v001"
        self._probe_root.mkdir(parents=True, exist_ok=True)
        # dense_context_union wraps the real BallDetector in DetectorObserver.
        detector = self.det.detector
        original_infer = detector._infer
        self._probe_active_frame = None
        self._probe_center = None

        def observed_infer(array):
            fid, center = self._probe_active_frame, self._probe_center
            if center is None or fid != center + 1:
                return original_infer(array)
            started = time.perf_counter()
            record = dict(input_frame=fid, center_frame=center,
                          triplet_frames=[fid-2, fid-1, fid], output_center_channel=1)
            record["model_input"] = _array_record(
                array, self._probe_root/f"{self._probe_video_id}_input.npy")
            self._probe_seconds += time.perf_counter()-started
            output = original_infer(array)  # Same object passed in, one original call.
            started = time.perf_counter()
            record["model_output"] = _array_record(
                output, self._probe_root/f"{self._probe_video_id}_output.npy")
            heat = output[0, 1]
            finite = np.isfinite(heat)
            record["channel1_summary"] = dict(
                min=float(heat[finite].min()) if finite.any() else None,
                max=float(heat[finite].max()) if finite.any() else None,
                nonfinite_pixels=int(np.count_nonzero(~finite)),
                pixels_above_0_7=int(np.count_nonzero(heat > 0.7)))
            self._probe_calls.append(record)
            self._probe_seconds += time.perf_counter()-started
            return output  # Decoder receives the exact original return object.

        detector._infer = observed_infer
        context.info["engine_input_probe_v001"] = dict(centers=CENTERS,
            parent="participant.table_guard_v001.masked_solution:Solution",
            runtime_after_parent_prepare=self._probe_runtime,
            model_hook="self.det.detector._infer; attached after parent prepare/warmup",
            hash_encoding="SHA256 of C-order raw array bytes; dtype/shape separate",
            cost_scope="Diagnostic capture adds inference time; no uninstrumented FPS claim")
        return result

    def reset(self, video_meta):
        result = super().reset(video_meta)
        self._probe_active_frame = None
        self._probe_video_id = video_meta.video_id
        self._probe_center = CENTERS.get(video_meta.video_id)
        self._probe_rgb, self._probe_calls = [], []
        self._probe_seconds = 0.0
        return result

    def process_frame(self, frame_rgb, frame_meta):
        fid, center = frame_meta["frame_id"], self._probe_center
        self._probe_active_frame = fid
        try:
            if center is not None and center-1 <= fid <= center+1:
                started = time.perf_counter()
                row = dict(frame_id=fid, **_array_record(frame_rgb))
                self._probe_rgb.append(row)
                self._probe_seconds += time.perf_counter()-started
            return super().process_frame(frame_rgb, frame_meta)
        finally:
            self._probe_active_frame = None

    def finish_video(self, video_meta):
        result = super().finish_video(video_meta)
        if self._probe_center is not None:
            center = self._probe_center
            receipt = dict(schema="engine_input_probe.v1", video_id=video_meta.video_id,
                runtime_after_parent_prepare=self._probe_runtime,
                center_frame=center, requested_rgb_frames=[center-1, center, center+1],
                rgb=self._probe_rgb, model_calls=self._probe_calls,
                complete=([r["frame_id"] for r in self._probe_rgb] == [center-1, center, center+1]
                          and len(self._probe_calls) == 1),
                probe_overhead_seconds=self._probe_seconds,
                cost_scope="Includes array hashes/saves/summaries; excludes parent/model work, "
                           "small hook bookkeeping and this final JSON write. All add to runner FPS.",
                model_mapping="At input f: RGB [f-2,f-1,f] -> normalized channels "
                              "[0:3,3:6,6:9]; output ch1 is native f-1")
            (self._probe_root/f"{video_meta.video_id}.json").write_text(
                json.dumps(receipt, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
        return result
