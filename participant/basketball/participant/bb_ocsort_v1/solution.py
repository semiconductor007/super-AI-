import json
from pathlib import Path
import numpy as np
from core.types import Track
from ..solution import Solution as OfficialSolution
from .ocsort import OCSort

class Solution(OfficialSolution):
    def prepare(self,context):
        super().prepare(context)
        self.config=json.loads((Path(__file__).resolve().parent.parent/'configs/bb_ocsort_v1.json').read_text(encoding='utf-8'))
        context.info.update(tracker='OC_SORT_8462e7e_tracking_only',tracker_config=self.config)
    def reset(self,video_meta):
        self.video_meta=video_meta
        self.tracker=OCSort(**self.config['tracker'])
    def process_frame(self,frame_rgb,frame_meta):
        dets=self.det.detect(frame_rgb); h,w=frame_rgb.shape[:2]
        result=self.tracker.update(dets.copy(),(h,w),(h,w)); self.last_raw=result.copy(); out=[]
        for row in result:
            box=np.asarray(row[:4],dtype=np.float64).copy()
            box[[0,2]]=np.clip(box[[0,2]],0,w); box[[1,3]]=np.clip(box[[1,3]],0,h)
            if np.isfinite(box).all() and box[0]<box[2] and box[1]<box[3]:
                out.append(Track(frame_id=frame_meta['frame_id'],track_id=int(row[4]),bbox=tuple(float(x) for x in box)))
        return out
