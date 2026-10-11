"""Explicit E03-S entry; official detector/weight/preparation are inherited.

Initial evaluated scope is the official 25fps, 1920x1080 public input. Local
trajectory replay does not verify detector inference or full processing FPS.
"""
import hashlib
import json
import math
from pathlib import Path

from core.types import Landing
from .solution import Solution as OfficialSolution
from .e03_events import EventConfig, generate_events

ROOT = Path(__file__).resolve().parent
OFFICIAL_WEIGHT_SHA256 = 'a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'


class Solution(OfficialSolution):
    def __init__(self):
        self.event_config = EventConfig(**json.loads((ROOT/'configs/e03_s.json').read_text(encoding='utf8')))

    def prepare(self, context):
        weight = ROOT/'weights/ball.onnx'
        if hashlib.sha256(weight.read_bytes()).hexdigest() != OFFICIAL_WEIGHT_SHA256:
            raise ValueError('E03 requires the original official ball.onnx')
        super().prepare(context)
        context.info.update(e03_config=self.event_config.to_dict(),
            e03_base='original official detector and chronological 10-frame gap',
            e03_output='selected observed ball center; no repeated ch1 offset',
            e03_runtime_dependencies='inner participant only')

    def reset(self, video_meta):
        if (video_meta.fps, video_meta.width, video_meta.height) != (25,1920,1080):
            raise ValueError('Initial E03 trial supports 25fps 1920x1080; other scales are unvalidated')
        super().reset(video_meta)
        self.video_meta = video_meta
        self.observations = []
        self.processed = 0
        self.previous_time = None
        self.time_source = None
        self.finished = False
        self.event_diagnostics = None

    def process_frame(self, frame_rgb, frame_meta):
        fid = frame_meta['frame_id']
        if self.finished or fid != self.processed:
            raise ValueError('Require contiguous processing frame IDs before finish')
        if (frame_meta['width'],frame_meta['height']) != (self.video_meta.width,self.video_meta.height):
            raise ValueError('Frame dimensions changed')
        pts = frame_meta.get('pts')
        mode = 'manifest_frame_clock' if pts is None else 'provided_pts_seconds'
        if self.time_source is not None and mode != self.time_source:
            raise ValueError('Timestamp source cannot change mid-video')
        self.time_source = mode
        current_time = fid/self.video_meta.fps if pts is None else float(pts)
        if not math.isfinite(current_time) or (self.previous_time is not None and current_time <= self.previous_time):
            raise ValueError('Require finite increasing frame timestamps')
        detection = self.det.detect(frame_rgb,frame_meta['width'],frame_meta['height'])
        # ch1 at processing fid observes fid-1. The negative prefill is excluded.
        if fid:
            row = dict(frame_id=fid-1,timestamp_sec=self.previous_time,visible=detection is not None)
            if detection is not None:
                row.update(x=detection['x'],y=detection['y'],confidence=detection['conf'])
            self.observations.append(row)
        self.previous_time = current_time
        self.processed += 1
        return []

    def finish_video(self, video_meta):
        if self.finished:
            return []
        if video_meta.video_id != self.video_meta.video_id or self.processed != video_meta.n_frames:
            raise ValueError('Finish metadata/frame count differs from current video')
        self.finished = True
        selected, self.event_diagnostics = generate_events(self.observations,self.event_config)
        self.event_diagnostics.update(timestamp_source=self.time_source,
            processing_frames=self.processed,negative_prefill_excluded=True,
            final_frame_unobserved=True,new_tail_inference=False)
        return [Landing(frame_id=p['frame_id'],x=p['x'],y=p['y']) for p in selected]
