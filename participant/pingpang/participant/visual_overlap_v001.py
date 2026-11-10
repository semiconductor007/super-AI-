"""Overlap the official decoder with the final visual model, in frame order."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor

from .visual_calibration_v001.solution import Solution as VisualSolution


class Solution(VisualSolution):
    def prepare(self, context):
        self._pending = deque()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pingpang-inference")
        try:
            self._worker.submit(super().prepare, context).result()
        except BaseException:
            self._worker.shutdown(wait=True)
            raise
        context.info["frame_overlap"] = {"max_pending_frames": 2}

    def reset(self, video_meta):
        # FIFO also drains any work left by a failed video before resetting.
        self._worker.submit(super().reset, video_meta).result()
        self._pending.clear()

    def _consume_frame(self):
        if self._pending.popleft().result():
            raise RuntimeError("Visual overlap expects all predictions at finish_video")

    def process_frame(self, frame_rgb, frame_meta):
        if len(self._pending) == 2:
            self._consume_frame()
        self._pending.append(self._worker.submit(super().process_frame, frame_rgb, frame_meta))
        return []

    def finish_video(self, video_meta):
        while self._pending:
            self._consume_frame()
        return self._worker.submit(super().finish_video, video_meta).result()
