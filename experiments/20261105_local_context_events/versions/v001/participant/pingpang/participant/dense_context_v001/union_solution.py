"""Explicit dense+fixed-window union entry with one native feature extraction."""
import json
from pathlib import Path
import time

from core.types import Landing
from ..p1_pts_parallel import Solution as P1Solution
from ..event_expert_fusion_v001.solution import Solution as CaptureSolution, DetectorObserver, media_sha256


class Solution(CaptureSolution):
    mode = "dense_context_union"

    def prepare(self, context):
        P1Solution.prepare(self,context)
        import torch
        from .union_runtime import Runtime
        torch.set_num_threads(2)
        weights = Path(__file__).resolve().parents[1] / "weights"
        names = ["dense_context_v001/model.pt","dense_context_v001/normalization.json",
                 "event_window_v001/model.pt","event_window_v001/normalization.json"]
        assets = [weights/name for name in names]
        self.event_runtime = Runtime(*assets)
        self.det = DetectorObserver(self.det,self)
        context.info["dense_context_union"] = dict(version="v001",decision_mode=self.mode,
            release="finish_video",minimum_separation_seconds=.08,shared_candidate_and_raw_features=True,
            sparse_window_membership_preserved=True,same_frame_tie="original_window",
            head_assets={name:media_sha256(path) for name,path in zip(names,assets)},
            table_model_loaded=False,lifting_model_loaded=False,spatial_redecode=False)

    def finish_video(self, video_meta):
        originals = self.finish_capture(video_meta)
        video = dict(clip_id=video_meta.video_id,width=video_meta.width,height=video_meta.height,
            frame_count=video_meta.n_frames,pts_seconds=[self.native_pts[f] for f in range(video_meta.n_frames)])
        try:
            result = self.event_runtime.predict(video,self.observations,originals)
            events = [Landing(frame_id=e["frame_id"],x=e["x"],y=e["y"]) for e in result["events"]]
            receipt = dict(video_id=video_meta.video_id,decision_mode=self.mode,frame_count=video_meta.n_frames,
                native_clock=self.time_source.receipt(),raw_observations=len(self.observations),
                precooldown_candidates=len(originals),parent_outputs=len(self.parent_events),
                full_candidates=len(result["candidates"]),windows=len(result["windows"]),
                old_window_candidates=len(result["old_window_candidates"]),old_windows=len(result["old_windows"]),
                dense_selected_events=len(result["dense_events"]),window_selected_events=len(result["window_events"]),
                selected_events=len(events),build_inputs_calls=result["build_inputs_calls"],
                event_decision_seconds=result["decision_seconds"],video_wall_seconds=time.perf_counter()-self.video_started,
                table_model_calls=0,lifting_model_calls=0,spatial_redecode=False,
                cost_scope="Whole video with one dense feature build and fixed sparse window expert; official runner determines inference FPS")
            folder = Path(self.context.output_dir)/"dense_context_union"
            folder.mkdir(parents=True,exist_ok=True)
            (folder/(video_meta.video_id+".json")).write_text(json.dumps(receipt,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
            return events
        finally:
            self.observations.clear()
            self.qualifying_candidates.clear()
            self.parent_events.clear()
