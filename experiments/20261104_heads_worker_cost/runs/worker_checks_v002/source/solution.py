"""Synchronous worker scores; unchanged parent events, features and release watermark."""
import json
from pathlib import Path
import time

from ..p1_pts_parallel import Solution as ParentSolution
from ..heads_runtime_v001.solution import DetectorObserver
from ..heads_runtime_v001.stream import StreamFilter
from .client import WorkerHeads


class JointWorkerSolution(ParentSolution):
    head_mode = "joint"

    def prepare(self, context):
        self.heads = None
        try:
            super().prepare(context)
            self.heads = WorkerHeads(Path(__file__).resolve().parents[1] / "weights/heads_final_v001",
                                     self.head_mode, Path(context.output_dir) / "heads_worker/worker_stderr.log")
            self.det = DetectorObserver(self.det, self)
            context.info["heads_runtime"] = self.heads.info
            self.head_stream = None
        except BaseException:
            self.close()
            raise

    def reset(self, video_meta):
        try:
            super().reset(video_meta)
            if self.head_stream is not None and not self.head_stream.closed:
                raise ValueError("Previous video was not completed")
            self.head_stream = StreamFilter(video_meta.width, video_meta.height, video_meta.n_frames,
                                            self.head_mode, self.heads)
            self.head_video_id = video_meta.video_id
            self.head_video_started = time.perf_counter()
        except BaseException:
            self.close()
            raise

    def process_frame(self, frame_rgb, frame_meta):
        try:
            parent_events = super().process_frame(frame_rgb, frame_meta)
            self.head_stream.enqueue(parent_events)
            return self.head_stream.release()
        except BaseException:
            self.close()
            raise

    def finish_video(self, video_meta):
        try:
            self.head_stream.enqueue(super().finish_video(video_meta))
            result = self.head_stream.release(eof=True)
            receipt = self.head_stream.receipt()
            receipt.update(video_id=self.head_video_id, native_clock=self.time_source.receipt(),
                           video_wall_seconds=time.perf_counter()-self.head_video_started,
                           worker_receipt=self.heads.receipt())
            folder = Path(self.context.output_dir) / "heads_runtime"
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / (self.head_video_id+".json")).open("x", encoding="utf-8") as stream:
                json.dump(receipt, stream, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
            self.head_stream.observations.clear()
            return result
        except BaseException:
            self.close()
            raise

    def close(self):
        if getattr(self, "heads", None) is not None:
            self.heads.close()
