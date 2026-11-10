"""Keep tracking state fixed while testing output boxes or birth threshold independently."""
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from core.types import Track
from ..official_reference import Solution as OfficialSolution
from ..bb_bytetrack_v1.basetrack import BaseTrack
from .byte_tracker import BYTETracker


class ReferenceSolution(OfficialSolution):
    variant = 'reference'

    def prepare(self, context):
        super().prepare(context)
        config_path = Path(__file__).resolve().parent.parent/'configs/bb_tracker_ablation_v1.json'
        self.config = json.loads(config_path.read_text(encoding='utf-8'))
        context.info.update(tracker='ByteTrack_single_factor_v1',variant=self.variant,tracker_config=self.config)

    def reset(self, video_meta):
        BaseTrack._count = 0
        self.video_meta = video_meta
        cfg = self.config['variants'][self.variant]
        args = SimpleNamespace(track_thresh=self.config['track_thresh'],match_thresh=self.config['match_thresh'],
            mot20=self.config['mot20'],track_buffer=self.config['lost_buffer_frames']*30.0/video_meta.fps,
            new_track_thresh=cfg['new_track_thresh'])
        self.tracker = BYTETracker(args,frame_rate=video_meta.fps)

    def process_frame(self, frame_rgb, frame_meta):
        dets = self.det.detect(frame_rgb)
        h,w = frame_rgb.shape[:2]
        tracks = self.tracker.update(dets.copy(),(h,w),(h,w))
        mode = self.config['variants'][self.variant]['output_box']
        out=[]; debug=[]
        for track in tracks:
            assert track.frame_id == self.tracker.frame_id
            raw = track.raw_bbox.copy()
            assert np.array_equal(raw,dets[track.detection_index,:4].astype(np.float64))
            box = raw.copy() if mode=='raw_detection' else np.asarray(track.tlbr,dtype=np.float64).copy()
            box[[0,2]]=np.clip(box[[0,2]],0,w); box[[1,3]]=np.clip(box[[1,3]],0,h)
            if np.isfinite(box).all() and box[0]<box[2] and box[1]<box[3]:
                out.append(Track(frame_id=frame_meta['frame_id'],track_id=int(track.track_id),
                    bbox=tuple(float(x) for x in box)))
                debug.append({'track_id':int(track.track_id),'detection_index':track.detection_index,
                    'raw_bbox':raw.tolist(),'smooth_bbox':np.asarray(track.tlbr).tolist(),'output_bbox':box.tolist()})
        self.last_debug={'outputs':debug,'detections':self.tracker.detection_debug}
        return out


class RawBoxSolution(ReferenceSolution):
    variant = 'raw_box'


class LowerBirthSolution(ReferenceSolution):
    variant = 'lower_birth'
