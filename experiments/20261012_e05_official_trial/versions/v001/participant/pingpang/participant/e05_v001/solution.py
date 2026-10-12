"""Participant-local E05 entry, inherited official detector and event generation."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from core.types import Landing
from ..solution import Solution as OfficialSolution
from .selection import Config, select

ROOT=Path(__file__).resolve().parent
WEIGHT_SHA='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'


class Solution(OfficialSolution):
    def __init__(self):
        self.config=Config(**json.loads((ROOT/'config.json').read_text(encoding='utf8')))

    def prepare(self,context):
        weight=ROOT.parent/'weights/ball.onnx'
        if hashlib.sha256(weight.read_bytes()).hexdigest()!=WEIGHT_SHA:
            raise ValueError('Require original official ball.onnx')
        super().prepare(context)
        context.info.update(e05_config=asdict(self.config),e05_source=str(Path(__file__).resolve()),
            e05_selection_source=str(ROOT/'selection.py'),e05_weight_path=str(weight.resolve()),
            e05_weight_sha256=WEIGHT_SHA,e05_candidate='official_Y_only',e05_output='unchanged observed centers')

    def reset(self,meta):
        if (meta.fps,meta.width,meta.height)!=(25,1920,1080):
            raise ValueError('v001 requires 25fps 1920x1080')
        super().reset(meta)
        self.meta=meta
        self.baseline=[]
        self.processed=0
        self.finished=False
        self.event_diagnostics=None

    def process_frame(self,frame_rgb,frame_meta):
        if self.finished or frame_meta['frame_id']!=self.processed:
            raise ValueError('Require contiguous processing frames before finish')
        if (frame_meta['width'],frame_meta['height'])!=(self.meta.width,self.meta.height):
            raise ValueError('Frame dimensions changed')
        # Preserve actual official behavior including its initial prefill;
        # delay writing because future baseline events must remain protected.
        self.baseline.extend(p.to_dict() for p in super().process_frame(frame_rgb,frame_meta))
        self.processed+=1
        return []

    def finish_video(self,meta):
        if self.finished:return []
        if meta.video_id!=self.meta.video_id or self.processed!=meta.n_frames:
            raise ValueError('Finish metadata/frame count differs from current video')
        self.baseline.extend(p.to_dict() for p in super().finish_video(meta))
        selected,self.event_diagnostics=select(self.traj,self.baseline,self.config)
        self.finished=True
        self.event_diagnostics.update(processed_frames=self.processed,tail_inference_added=False,
            detector_calls_per_process=1,initial_prefill='inherited official behavior')
        return [Landing(**p) for p in selected]
