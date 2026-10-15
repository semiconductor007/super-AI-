"""A every frame; image-only RF and gray linear classifier must both vote to close."""
from pathlib import Path
from ..bb_scene_gate_v1.solution import Solution as G1Solution
from ..bb_low_recovery_v1.solution import Solution as ASolution
from ..bb_scene_gate_v1.features import extract
from .features import structure,FEATURE_VERSION
from .linear import Linear,ConfirmState

class Solution(G1Solution):
    def prepare(self,context):
        super().prepare(context)
        self.confirm_model=Linear(Path(__file__).resolve().parent.parent/'weights/scene_confirm_v1.npz')
        assert self.confirm_model.feature_version==FEATURE_VERSION and self.gate_model.close_threshold==.52
        context.info.update(scene_gate='RF_gray_structure_consensus_v1',structural_threshold=self.confirm_model.close_threshold)
    def reset(self,video_meta):
        super().reset(video_meta); self.confirm_state=ConfirmState(self.confirm_model.close_threshold)
    def process_frame(self,frame_rgb,frame_meta):
        tracks=ASolution.process_frame(self,frame_rgb,frame_meta); self.last_pre_gate_tracks=tracks
        features=extract(frame_rgb); p=float(self.gate_model.predict_live(features)[0])
        margin=float(self.confirm_model.predict_margin(structure(features))[0]); allowed=self.confirm_state.update(p,margin)
        self.last_gate={'prob_live':p,'structural_margin':margin,'emit':allowed,'pre_gate_tracks':len(tracks)}
        return tracks if allowed else []
