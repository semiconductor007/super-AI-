"""Explicit research entry; deployment requires separately authorized weights."""
import json
from pathlib import Path
import time

from core.types import Landing
from ..p1_pts_parallel import Solution as P1Solution
from ..event_expert_fusion_v001.solution import Solution as CaptureSolution, DetectorObserver, media_sha256


class Solution(CaptureSolution):
    mode = "disagreement_fusion"

    def prepare(self, context):
        P1Solution.prepare(self, context)
        import torch
        from .runtime import Runtime
        torch.set_num_threads(2)
        weights = Path(__file__).resolve().parents[1] / "weights"
        relative_assets = ["event_runtime_fast_v001/trajectory.pt",
            "event_runtime_fast_v001/trajectory_normalization.json", "event_window_v001/model.pt",
            "event_window_v001/normalization.json", "event_disagreement_v001/model.pt",
            "event_disagreement_v001/normalization.json"]
        assets = [weights / name for name in relative_assets]
        self.event_runtime = Runtime(*assets)
        self.det = DetectorObserver(self.det, self)
        context.info["event_disagreement"] = dict(version="v001", decision_mode=self.mode,
            release="finish_video", local_candidate_gate=False, minimum_separation_seconds=.08,
            frozen_independent_experts=True, shared_candidate_and_raw_features=True,
            head_assets={name:media_sha256(path) for name,path in zip(relative_assets,assets)},
            table_model_loaded=False, lifting_model_loaded=False, spatial_redecode=False)

    def finish_video(self, video_meta):
        originals = self.finish_capture(video_meta)
        video = dict(clip_id=video_meta.video_id, width=video_meta.width, height=video_meta.height,
            frame_count=video_meta.n_frames, pts_seconds=[self.native_pts[f] for f in range(video_meta.n_frames)])
        try:
            result = self.event_runtime.predict(video, self.observations, originals)
            events = [Landing(frame_id=e["frame_id"], x=e["x"], y=e["y"]) for e in result["events"]]
            receipt = dict(video_id=video_meta.video_id, decision_mode=self.mode,
                frame_count=video_meta.n_frames, native_clock=self.time_source.receipt(),
                raw_observations=len(self.observations), precooldown_candidates=len(originals),
                parent_outputs=len(self.parent_events), full_candidates=len(result["candidates"]),
                windows=len(result["windows"]), fusion_rows=len(result["features"]), selected_events=len(events),
                old_selected_events=len(result["evidence"]["old_events"]),
                window_selected_events=len(result["evidence"]["window_events"]),
                original_union_events=len(result["evidence"]["union_events"]),
                build_inputs_calls=result["build_inputs_calls"], event_decision_seconds=result["decision_seconds"],
                video_wall_seconds=time.perf_counter()-self.video_started,
                table_model_calls=0, lifting_model_calls=0, spatial_redecode=False,
                cost_scope="Whole video with frozen2D experts and residual EOF decisions; official runner measures FPS")
            folder = Path(self.context.output_dir) / "event_disagreement"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / (video_meta.video_id + ".json")).write_text(
                json.dumps(receipt, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")
            return events
        finally:
            self.observations.clear()
            self.qualifying_candidates.clear()
            self.parent_events.clear()
