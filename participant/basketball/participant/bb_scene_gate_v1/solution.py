"""A keeps updating every frame; gate only filters returned output tracks."""
from pathlib import Path
from ..bb_low_recovery_v1.solution import Solution as ASolution
from .features import extract,FEATURE_VERSION
from .forest import Forest,GateState

class Solution(ASolution):
    def prepare(self,context):
        super().prepare(context)
        path=Path(__file__).resolve().parent.parent/'weights/scene_gate_v1.npz'
        self.gate_model=Forest(path)
        assert self.gate_model.feature_version==FEATURE_VERSION
        context.info.update(scene_gate='RF_image_only_v1',scene_gate_threshold=self.gate_model.close_threshold)
    def reset(self,video_meta):
        super().reset(video_meta)
        self.gate_state=GateState(self.gate_model.close_threshold,self.gate_model.close_after)
    def process_frame(self,frame_rgb,frame_meta):
        tracks=super().process_frame(frame_rgb,frame_meta)
        self.last_pre_gate_tracks=tracks
        p=float(self.gate_model.predict_live(extract(frame_rgb))[0])
        allowed=self.gate_state.update(p)
        self.last_gate={'prob_live':p,'emit':allowed,'pre_gate_tracks':len(tracks)}
        return tracks if allowed else []
