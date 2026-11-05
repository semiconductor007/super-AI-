"""Complete 2D event chain: shared P1 capture, expanded pool and EOF decisions.

No table/lifting model or second RGB pass is constructed here. The inherited
capture and NativeTime paths preserve the same detector observations and P1
pre-cooldown anchors as the complete spatial entry. This is the previously
source-validated trajectory architecture, with explicit full-development
deployment weights; it is not the stable P1 output filter.
"""
import json
from pathlib import Path
import time

from core.types import Landing
from ..p1_pts_parallel import Solution as P1Solution
from ..event_expert_fusion_v001.solution import (
    Solution as CaptureSolution, DetectorObserver, media_sha256,
)


class Solution(CaptureSolution):
    mode = "trajectory"

    def prepare(self, context):
        # Deliberately call P1 preparation: CaptureSolution.prepare constructs
        # spatial perception models, while its inherited capture methods do not.
        P1Solution.prepare(self, context)
        import torch
        from ..event_decision_v001.runtime import Runtime
        torch.set_num_threads(2)
        weights = Path(__file__).resolve().parents[1] / "weights/event_runtime_fast_v001"
        assets = [weights / "trajectory.pt", weights / "trajectory_normalization.json"]
        self.event_runtime = Runtime(*assets)
        self.det = DetectorObserver(self.det, self)
        context.info["event_runtime_fast"] = dict(
            version="v001", decision_mode=self.mode, release="finish_video",
            candidate_pool="P1 precooldown + E03 R12 + native 80ms localization",
            minimum_separation_seconds=.08, event_torch_threads=torch.get_num_threads(),
            head_assets={p.name: media_sha256(p) for p in assets},
            table_model_loaded=False, lifting_model_loaded=False,
            spatial_redecode=False)

    def finish_video(self, video_meta):
        originals = self.finish_capture(video_meta)
        video = dict(clip_id=video_meta.video_id, width=video_meta.width,
            height=video_meta.height, frame_count=video_meta.n_frames,
            pts_seconds=[self.native_pts[f] for f in range(video_meta.n_frames)])
        try:
            tick = time.perf_counter()
            result = self.event_runtime.predict(video, self.observations, originals)
            decision_seconds = time.perf_counter() - tick
            events = [Landing(frame_id=p["frame_id"], x=p["x"], y=p["y"])
                      for p in result["events"]]
            receipt = dict(video_id=video_meta.video_id, decision_mode=self.mode,
                frame_count=video_meta.n_frames, native_clock=self.time_source.receipt(),
                raw_observations=len(self.observations), precooldown_candidates=len(originals),
                parent_outputs=len(self.parent_events), full_candidates=len(result["candidates"]),
                selected_events=len(events), event_decision_seconds=decision_seconds,
                video_wall_seconds=time.perf_counter()-self.video_started,
                table_model_calls=0, lifting_model_calls=0, spatial_redecode=False,
                cost_scope="Whole video lifecycle with full2D EOF decisions; official runner determines inference FPS")
            folder = Path(self.context.output_dir) / "event_runtime_fast_trajectory"
            folder.mkdir(parents=True, exist_ok=True)
            with (folder / (video_meta.video_id + ".json")).open("w", encoding="utf-8") as stream:
                json.dump(receipt, stream, ensure_ascii=False, allow_nan=False)
                stream.write("\n")
            return events
        finally:
            self.observations.clear()
            self.qualifying_candidates.clear()
            self.parent_events.clear()
