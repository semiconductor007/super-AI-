"""Unchanged A detections/lifecycle/thresholds, only camera-warp predicted states."""
from ..bb_low_recovery_v1.solution import Solution as ASolution
from .byte_tracker import BYTETracker
from .gmc import CameraMotion

class Solution(ASolution):
    def prepare(self,context):
        super().prepare(context); context.info.update(tracker='A_plus_GMC_similarity_XYAH_v1')
    def reset(self,video_meta):
        super().reset(video_meta)
        self.tracker=BYTETracker(self.tracker.args,frame_rate=video_meta.fps); self.gmc=CameraMotion()
    def process_frame(self,frame_rgb,frame_meta):
        # Parent expects one detector call. Cache this frame's result locally.
        detector=self.det; dets=detector.detect(frame_rgb)
        self.tracker.warp=self.gmc.update(frame_rgb,dets)
        class FrameDetector:
            def detect(self,image): return dets.copy()
        self.det=FrameDetector()
        try: return super().process_frame(frame_rgb,frame_meta)
        finally: self.det=detector
