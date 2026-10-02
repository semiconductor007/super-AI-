"""Experimental event adapter; trained detector and official framework stay intact."""
import json
import numpy as np
import torch
from participant.blurball_trained_eval.solution import Solution as TrainedSolution
from core.types import Landing
from event_impulse import detect_impulses

class Solution(TrainedSolution):
    def prepare(self, context):
        super().prepare(context)
        if self.mode != "robust":
            raise ValueError("The impulse candidate requires robust mode")
        self.config["selection_basis"] = "Frozen internally-selected detector; public-developed event impulse ablation"
        context.info.update(event_method="impulse_without_reversal",
                            event_development_public_gt_used=True,
                            event_hyperparameter_sweep=False)
        (self.output/"effective_config.json").write_text(json.dumps(context.info,ensure_ascii=False,indent=2))

    def finish_video(self, video_meta):
        self.track.extend(self.stream.finish())
        ids = [p["frame_id"] for p in self.track]
        if ids != list(range(self.n_received)):
            raise RuntimeError("Exactly one track row per original frame required")
        trajectory = np.asarray([[p["frame_id"],p["x"] if p["visible"] else np.nan,
            p["y"] if p["visible"] else np.nan,p["confidence"]] for p in self.track],dtype=float).reshape(-1,4)
        events,diagnostics = detect_impulses(trajectory)
        diagnostics.update(video_id=video_meta.video_id,frames_received=self.n_received,
            track_rows=len(self.track),visible_frames=sum(p["visible"] for p in self.track),
            torch_peak_allocated_mib=torch.cuda.max_memory_allocated(self.predictor.device)/1024**2,
            torch_peak_reserved_mib=torch.cuda.max_memory_reserved(self.predictor.device)/1024**2)
        (self.output/f"{video_meta.video_id}_track.jsonl").write_text(
            "".join(json.dumps(p,ensure_ascii=False,allow_nan=False)+"\n" for p in self.track))
        (self.output/f"{video_meta.video_id}_events.json").write_text(
            json.dumps(dict(events=events,diagnostics=diagnostics),ensure_ascii=False,indent=2))
        return [Landing(frame_id=e["frame_id"],x=e["x"],y=e["y"]) for e in events]

