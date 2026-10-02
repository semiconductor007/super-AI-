"""Competition lifecycle adapter for fixed pretrained BlurBall inference."""
from dataclasses import asdict
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch

from core.types import Landing, RunContext, VideoMeta
from .base_solution import BaseSolution
from .blurball_runtime.inference import BlurBallPredictor, BlurBallStream
from .bounce_events import BounceConfig, detect_bounces


class Solution(BaseSolution):
    def prepare(self, context: RunContext) -> None:
        config_path = Path(__file__).with_name("blurball_config.json")
        self.config = json.loads(config_path.read_text())
        # Environment override is for the predeclared complete-run ablation.
        self.mode = os.environ.get("BLURBALL_BOUNCE_MODE", self.config["bounce_mode"])
        self.bounce_config = BounceConfig(mode=self.mode)
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = True
        self.predictor = BlurBallPredictor(
            Path(__file__).parent / "weights" / "blurball_best",
            device=self.config["device"], threshold=self.config["threshold"],
            amp=self.config["amp"])
        self.predictor.warmup(self.config["batch_size"])
        self.output = Path(context.output_dir) / "diagnostics"
        self.output.mkdir(parents=True, exist_ok=True)
        self.stream = BlurBallStream(self.predictor, step=self.config["step"],
                                     batch_size=self.config["batch_size"])
        context.info.update(backend="blurball_pytorch_fp16", config=self.config,
                            bounce_config=asdict(self.bounce_config),
                            upstream_commit="2f0f5496f7ba4b5b1a36790749935121b2ce972d",
                            checkpoint=self.predictor.checkpoint_metadata)
        (self.output / "effective_config.json").write_text(
            json.dumps(context.info, ensure_ascii=False, indent=2))

    def reset(self, video_meta: VideoMeta) -> None:
        self.stream.reset()
        self.track = []
        self.n_received = 0
        torch.cuda.reset_peak_memory_stats(self.predictor.device)

    def process_frame(self, frame_rgb, frame_meta) -> list[Landing]:
        self.track.extend(self.stream.push(frame_rgb, frame_meta["frame_id"]))
        self.n_received += 1
        return []

    def finish_video(self, video_meta: VideoMeta) -> list[Landing]:
        self.track.extend(self.stream.finish())
        ids = [row["frame_id"] for row in self.track]
        if ids != list(range(self.n_received)):
            raise RuntimeError("BlurBall did not return exactly one track row per original frame")
        trajectory = np.asarray([
            [p["frame_id"], p["x"] if p["visible"] else np.nan,
             p["y"] if p["visible"] else np.nan, p["confidence"]]
            for p in self.track], dtype=float).reshape(-1, 4)
        events, diagnostics = detect_bounces(trajectory, self.bounce_config)
        diagnostics.update(video_id=video_meta.video_id, frames_received=self.n_received,
                           track_rows=len(self.track),
                           visible_frames=sum(row["visible"] for row in self.track),
                           torch_peak_allocated_mib=torch.cuda.max_memory_allocated(self.predictor.device)/1024**2,
                           torch_peak_reserved_mib=torch.cuda.max_memory_reserved(self.predictor.device)/1024**2)
        with (self.output / f"{video_meta.video_id}_track.jsonl").open("w") as handle:
            for row in self.track:
                handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        (self.output / f"{video_meta.video_id}_events.json").write_text(
            json.dumps({"events": events, "diagnostics": diagnostics}, ensure_ascii=False, indent=2))
        return [Landing(frame_id=e["frame_id"], x=e["x"], y=e["y"]) for e in events]
