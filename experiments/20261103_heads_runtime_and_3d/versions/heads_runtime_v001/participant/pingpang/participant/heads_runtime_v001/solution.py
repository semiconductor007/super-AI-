"""Unchanged parent P1/AUTO2 decisions, delayed and deleted by frozen CPU heads."""
import json
from pathlib import Path
import time

from ..p1_pts_parallel import Solution as ParentSolution
from .loader import CPUHeads
from .stream import StreamFilter


class DetectorObserver:
    def __init__(self, detector, owner):
        self.detector, self.owner = detector, owner

    def reset(self):
        return self.detector.reset()

    def detect(self, image, width, height):
        value = self.detector.detect(image, width, height)
        state = self.owner.head_stream
        if (width, height) != (state.width, state.height):
            raise ValueError("Detector dimensions changed")
        fid = self.owner.current_input_frame
        state.observe(fid, self.owner.native_pts[fid], value)
        return value


class JointSolution(ParentSolution):
    head_mode = "joint"

    def prepare(self, context):
        super().prepare(context)  # Parent warm-up happens before observer installation.
        self.heads = CPUHeads(Path(__file__).resolve().parents[1] / "weights/heads_final_v001", self.head_mode)
        self.det = DetectorObserver(self.det, self)
        context.info["heads_runtime"] = self.heads.info
        self.head_stream = None

    def reset(self, video_meta):
        super().reset(video_meta)
        if self.head_stream is not None and not self.head_stream.closed:
            raise ValueError("Previous video was not completed")
        self.head_stream = StreamFilter(video_meta.width, video_meta.height, video_meta.n_frames,
                                        self.head_mode, self.heads)
        self.head_video_id = video_meta.video_id
        self.head_video_started = time.perf_counter()

    def process_frame(self, frame_rgb, frame_meta):
        parent_events = super().process_frame(frame_rgb, frame_meta)
        self.head_stream.enqueue(parent_events)
        return self.head_stream.release()

    def finish_video(self, video_meta):
        self.head_stream.enqueue(super().finish_video(video_meta))
        result = self.head_stream.release(eof=True)
        receipt = self.head_stream.receipt()
        receipt.update(video_id=self.head_video_id, native_clock=self.time_source.receipt(),
                       video_wall_seconds=time.perf_counter()-self.head_video_started)
        folder = Path(self.context.output_dir) / "heads_runtime"
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / (self.head_video_id + ".json")).open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
        # Keep compact decisions for receipt only; do not retain all raw evidence between videos.
        self.head_stream.observations.clear()
        return result


class TCNSolution(JointSolution):
    head_mode = "tcn"
