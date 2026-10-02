"""Isolated candidate: fixed ball model, learned table bounds, pre-NMS filter."""
import json
import numpy as np
import torch
from core.types import Landing
from participant.blurball_trained_eval.solution import Solution as TrainedSolution
from roi_events import detect_impulses
from table_runtime import TableLocator


class Solution(TrainedSolution):
    def prepare(self,context):
        super().prepare(context)
        if self.mode!='robust':
            raise ValueError('ROI candidate requires robust mode')
        self.locator=TableLocator(self.predictor.device)
        context.info.update(event_method='impulse_with_table_bounds',
                            table_model=self.locator.provenance,
                            table_sampling_frames=[0,12,24],table_confidence=0.5,
                            table_padding_at_1080=20,table_agreement_iou=0.5,
                            event_development_public_gt_used=True,
                            table_training_public_gt_used=False)
        (self.output/'effective_config.json').write_text(json.dumps(context.info,indent=2))

    def reset(self,video_meta):
        super().reset(video_meta)
        self.table_frames=[]

    def process_frame(self,frame_rgb,frame_meta):
        if frame_meta['frame_id'] in (0,12,24):
            self.table_frames.append(frame_rgb.copy())
        return super().process_frame(frame_rgb,frame_meta)

    def finish_video(self,video_meta):
        self.track.extend(self.stream.finish())
        if [p['frame_id'] for p in self.track]!=list(range(self.n_received)):
            raise RuntimeError('Exactly one track row per original frame required')
        bounds,table_diagnostics=self.locator.locate(self.table_frames)
        trajectory=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,
                                p['y'] if p['visible'] else np.nan,p['confidence']]
                               for p in self.track],dtype=float).reshape(-1,4)
        events,diagnostics=detect_impulses(trajectory,bounds)
        diagnostics.update(video_id=video_meta.video_id,frames_received=self.n_received,
                           track_rows=len(self.track),table_bounds=bounds,table=table_diagnostics,
                           torch_peak_allocated_mib=torch.cuda.max_memory_allocated(self.predictor.device)/1024**2)
        (self.output/f'{video_meta.video_id}_track.jsonl').write_text(''.join(
            json.dumps(p,allow_nan=False)+'\n' for p in self.track))
        (self.output/f'{video_meta.video_id}_events.json').write_text(
            json.dumps(dict(events=events,diagnostics=diagnostics),indent=2))
        return [Landing(frame_id=e['frame_id'],x=e['x'],y=e['y']) for e in events]
