"""Reuse detector and output logic; only guarded old-track recovery is optional."""
import json
from pathlib import Path
from types import SimpleNamespace
from ..bb_tracker_ablation_v1.solution import ReferenceSolution
from ..bb_bytetrack_v1.basetrack import BaseTrack
from .byte_tracker import BYTETracker

class DiagnosticSolution(ReferenceSolution):
    variant='reference'
    def prepare(self,context):
        super().prepare(context)
        self.config=json.loads((Path(__file__).resolve().parent.parent/'configs/bb_low_recovery_v1.json').read_text(encoding='utf-8'))
        context.info.update(tracker='ByteTrack_guarded_low_recovery_v1',variant=self.variant,tracker_config=self.config)
    def reset(self,video_meta):
        BaseTrack._count=0; self.video_meta=video_meta
        args=SimpleNamespace(track_thresh=self.config['track_thresh'],match_thresh=self.config['match_thresh'],
            mot20=self.config['mot20'],track_buffer=self.config['lost_buffer_frames']*30./video_meta.fps,
            new_track_thresh=.7,recover_lost_low=self.variant=='recovery',
            recovery_max_gap=self.config['recovery_max_gap'],recovery_min_iou=self.config['recovery_min_iou'])
        self.tracker=BYTETracker(args,frame_rate=video_meta.fps)
    def process_frame(self,frame_rgb,frame_meta):
        result=super().process_frame(frame_rgb,frame_meta)
        self.last_debug.update(low_pool=self.tracker.low_pool,recovery_events=self.tracker.recovery_events)
        return result

class Solution(DiagnosticSolution):
    variant='recovery'
