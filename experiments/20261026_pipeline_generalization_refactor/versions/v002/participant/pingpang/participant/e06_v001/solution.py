"""Official detector and gate followed by a participant-local spatial prior."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from core.types import Landing
from ..official_reference import Solution as OfficialSolution
from .prior import Config, build_prior, select

ROOT=Path(__file__).resolve().parent
BALL_SHA='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
TABLE_SHA='484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f'
SAMPLE_FRAMES=(0,12,24)


class Solution(OfficialSolution):
    def __init__(self):
        self.config=Config(**json.loads((ROOT/'config.json').read_text(encoding='utf8')))
        self.output=None

    def prepare(self,context):
        weight=ROOT.parent/'weights/ball.onnx'
        if hashlib.sha256(weight.read_bytes()).hexdigest()!=BALL_SHA:
            raise ValueError('Require original ball.onnx')
        # Avoid importing the table stack in disabled mode or cache replay.
        self.locator=None
        if self.config.enabled:
            table_weight=ROOT.parent/'weights/e06/table_epoch4.pth'
            if hashlib.sha256(table_weight.read_bytes()).hexdigest()!=TABLE_SHA:
                raise ValueError('Require internally selected table epoch4')
            from .table import TableLocator
            self.locator=TableLocator(table_weight,'cuda:0')
        super().prepare(context)
        self.output=Path(context.output_dir)/'diagnostics';self.output.mkdir(parents=True,exist_ok=True)
        context.info.update(e06_config=asdict(self.config),e06_module=str(Path(__file__).resolve()),
                            e06_ball_sha256=BALL_SHA,e06_table_sha256=TABLE_SHA if self.config.enabled else None,
                            e06_selection='bounded outside evidence after unchanged B0 gate',
                            e06_table_samples=list(SAMPLE_FRAMES),e06_runtime_external_code_dependencies=False)

    def reset(self,meta):
        # Accept metadata from the official runner; its FPS may be rounded.
        # A near-25fps stream must not be rejected by a fixed-format gate.
        super().reset(meta)
        self.meta=meta;self.baseline=[];self.table_frames=[]
        self.processed=0;self.finished=False;self.event_diagnostics=None

    def process_frame(self,frame_rgb,frame_meta):
        if self.finished or frame_meta['frame_id']!=self.processed:
            raise ValueError('Require contiguous frames before finish')
        if (frame_meta['width'],frame_meta['height'])!=(self.meta.width,self.meta.height):
            raise ValueError('Frame dimensions changed')
        if (self.config.enabled and self.meta.n_frames/self.meta.fps<=self.config.max_video_seconds
                and frame_meta['frame_id'] in SAMPLE_FRAMES):
            self.table_frames.append(frame_rgb.copy())
        self.baseline.extend(p.to_dict() for p in super().process_frame(frame_rgb,frame_meta))
        self.processed+=1
        return []

    def finish_video(self,meta):
        if self.finished:return []
        if meta.video_id!=self.meta.video_id or self.processed!=meta.n_frames:
            raise ValueError('Finish metadata/frame count differs')
        self.baseline.extend(p.to_dict() for p in super().finish_video(meta))
        observations=[]
        if self.config.enabled and meta.n_frames/meta.fps<=self.config.max_video_seconds:
            _,table=self.locator.locate(self.table_frames)
            observations=table['observations']
        prior=build_prior(observations,meta.width,meta.height,meta.fps,meta.n_frames,self.config)
        selected,self.event_diagnostics=select(self.baseline,prior,self.config)
        self.finished=True
        self.event_diagnostics.update(processed_frames=self.processed,table_sample_frames=list(SAMPLE_FRAMES),
                                      initial_prefill='unchanged official',tail_inference_added=False)
        if self.output is not None:
            (self.output/f'{meta.video_id}_events.json').write_text(json.dumps(self.event_diagnostics,indent=2)+'\n',encoding='utf8')
        return [Landing(**p) for p in selected]
