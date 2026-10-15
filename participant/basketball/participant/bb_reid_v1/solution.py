"""One detector call/frame, image appearance only; no GT or scene metadata inputs."""
from pathlib import Path
from ..bb_low_recovery_v1.solution import Solution as ASolution
from .byte_tracker import BYTETracker
from .embedder import Embedder

class Solution(ASolution):
    def prepare(self,context):
        super().prepare(context)
        self.embedder=Embedder(Path(__file__).resolve().parent.parent/'weights/osnet_x0_25_msmt17.onnx')
        context.info.update(tracker='A_high_score_OSNet_v1',ReID_backend=self.embedder.session.get_providers()[0])
    def reset(self,video_meta):
        super().reset(video_meta); self.tracker=BYTETracker(self.tracker.args,frame_rate=video_meta.fps)
    def process_frame(self,frame_rgb,frame_meta):
        detector=self.det; dets=detector.detect(frame_rgb); self.tracker.detection_features=self.embedder.extract(frame_rgb,dets)
        class FrameDetector:
            def detect(self,image): return dets.copy()
        self.det=FrameDetector()
        try: return super().process_frame(frame_rgb,frame_meta)
        finally: self.det=detector
