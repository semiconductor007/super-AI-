"""Official detector unchanged, complete ByteTrack tracking lifecycle added."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from core.types import Track
from ..solution import Solution as OfficialSolution
from .basetrack import BaseTrack
from .byte_tracker import BYTETracker


class Solution(OfficialSolution):
    def prepare(self,context):
        super().prepare(context)
        config_path=Path(__file__).resolve().parent.parent/'configs/bb_bytetrack_v1.json'
        self.config=json.loads(config_path.read_text(encoding='utf-8'))
        context.info.update(tracker='ByteTrack_numpy_scipy_v1',tracker_config=self.config)

    def reset(self,video_meta):
        BaseTrack._count=0
        self.video_meta=video_meta
        # Upstream normalizes its buffer by frame_rate/30. Keep 30 lost frames,
        # matching the reference's max_age, at any input FPS.
        args=SimpleNamespace(track_thresh=self.config['track_thresh'],
            match_thresh=self.config['match_thresh'],mot20=self.config['mot20'],
            track_buffer=self.config['lost_buffer_frames']*30.0/video_meta.fps)
        self.tracker=BYTETracker(args,frame_rate=video_meta.fps)

    def process_frame(self,frame_rgb,frame_meta):
        dets=self.det.detect(frame_rgb)
        h,w=frame_rgb.shape[:2]
        # Detector already returns original pixels: use equal shapes, scale=1.
        tracks=self.tracker.update(dets.copy(),(h,w),(h,w))
        out=[]
        for track in tracks:
            box=np.asarray(track.tlbr,dtype=np.float64).copy()
            box[[0,2]]=np.clip(box[[0,2]],0,w)
            box[[1,3]]=np.clip(box[[1,3]],0,h)
            if np.isfinite(box).all() and box[0]<box[2] and box[1]<box[3]:
                out.append(Track(frame_id=frame_meta['frame_id'],
                    track_id=int(track.track_id),bbox=tuple(float(x) for x in box)))
        return out
