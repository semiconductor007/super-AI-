"""Frozen v2 inference with demand-driven pose checks; no scoring change."""
import hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from core.types import Landing
from participant.bounce_events import BounceConfig
from participant.table_contact_v2.solution import Solution as FrozenSolution,ROOT
from participant.table_contact_v2.events import detect_events
from .scheduling import lazy_nms


class Solution(FrozenSolution):
    def prepare(self,context):
        cfg=json.loads((ROOT/'configs/contact_lazy_v3.json').read_text())
        base=ROOT/'configs/table_contact_v2.json'
        if hashlib.sha256(base.read_bytes()).hexdigest()!=cfg['frozen_v2_config_sha256']:raise ValueError('Frozen v2 config changed')
        super().prepare(context)
        if self.mode!='independent_wrists':raise ValueError('Lazy candidate supports frozen independent_wrists mode only')
        self.lazy_config=cfg
        context.info.update(pose_scheduling='lazy_score_order_nms',lazy_config=cfg,postprocessing_scores_unchanged=True,
                            pose_batch_numeric_equivalence='Must verify full run; cached pose decisions are exactly equivalent.')
        (self.output/'effective_config.json').write_text(json.dumps(context.info,ensure_ascii=False,indent=2))

    def finish_video(self,video_meta):
        self.track.extend(self.stream.finish())
        if [p['frame_id'] for p in self.track]!=list(range(self.n_received)):raise RuntimeError('Exactly one track row per original frame required')
        bounds,table=self.locator.locate(self.table_frames)
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in self.track],dtype=float).reshape(-1,4)
        candidates=[]
        def capture(rows):candidates.extend(rows);return rows,{}
        _,diagnostic=detect_events(a,bounds,self.mode,capture)
        all_poses={};started=time.perf_counter()
        def infer_batch(rows):
            poses=self.wrists.infer({c['frame_id']:self.pose_frames[c['frame_id']] for c in rows})
            all_poses.update(poses);return poses
        def classify(c,poses):
            kept,d=self.wrists.filter_with_poses([c],poses,self.frame_size)
            return bool(kept),d['evidence'][0]
        events,lazy=lazy_nms(candidates,infer_batch,classify,self.lazy_config['batch_size'],BounceConfig().min_gap)
        lazy.update(pose_seconds=time.perf_counter()-started,poses=all_poses)
        diagnostic.update(events=len(events),candidate_filter=lazy,video_id=video_meta.video_id,
                          frames_received=self.n_received,track_rows=len(self.track),table_bounds=bounds,table=table,
                          torch_peak_allocated_mib=torch.cuda.max_memory_allocated(self.predictor.device)/1024**2,
                          torch_peak_reserved_mib=torch.cuda.max_memory_reserved(self.predictor.device)/1024**2,
                          pose_device=str(self.wrists.device),pose_peak_allocated_mib=torch.cuda.max_memory_allocated(self.wrists.device)/1024**2)
        (self.output/f'{video_meta.video_id}_track.jsonl').write_text(''.join(json.dumps(p,allow_nan=False)+'\n' for p in self.track))
        (self.output/f'{video_meta.video_id}_events.json').write_text(json.dumps(dict(events=events,diagnostics=diagnostic),indent=2))
        return [Landing(frame_id=e['frame_id'],x=e['x'],y=e['y']) for e in events]
