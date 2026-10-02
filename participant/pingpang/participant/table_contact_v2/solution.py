"""Official lifecycle; all runtime dependencies live inside participant code zone."""
import hashlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
import torch
from core.types import Landing
from participant.blurball_solution import Solution as FrozenSolution
from participant.blurball_runtime.inference import BlurBallPredictor,BlurBallStream
from .events import detect_events
from .table import TableLocator
from .wrists import WristFilter

ROOT=Path(__file__).resolve().parents[1]


class Solution(FrozenSolution):
    def prepare(self,context):
        self.config=json.loads((ROOT/'configs/table_contact_v2.json').read_text())
        self.mode=os.environ.get('TABLE_CONTACT_MODE',self.config['event_mode'])
        if self.mode not in ('baseline','independent_sides','independent_wrists'):raise ValueError('Unknown event mode')
        paths={}
        for key in ('ball','table',*(('pose',) if self.mode=='independent_wrists' else ())):
            row=self.config[key];path=(ROOT/row['path']).resolve(strict=True)
            if not path.is_relative_to(ROOT):raise ValueError('Weight path escapes participant code zone')
            if hashlib.sha256(path.read_bytes()).hexdigest()!=row['sha256']:raise ValueError(f'{key} checkpoint hash mismatch')
            paths[key]=path
        torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=True
        self.predictor=BlurBallPredictor(paths['ball'],device='cuda:0',threshold=self.config['ball_threshold'],amp=self.config['amp'])
        if self.predictor.checkpoint_metadata.get('epoch')!=8:raise ValueError('Expected internally selected ball epoch8')
        self.predictor.warmup(self.config['batch_size'])
        self.locator=TableLocator(paths['table'],self.predictor.device)
        self.stream=BlurBallStream(self.predictor,step=self.config['step'],batch_size=self.config['batch_size'])
        self.wrists=WristFilter(paths['pose'],'cuda:1' if torch.cuda.device_count()>1 else 'cuda:0',self.config['pose']) if self.mode=='independent_wrists' else None
        self.output=Path(context.output_dir)/'diagnostics';self.output.mkdir(parents=True,exist_ok=True)
        context.info.update(backend='blurball_trained_fp16_table_roi',event_mode=self.mode,
                            config=self.config,ball_checkpoint=self.predictor.checkpoint_metadata,
                            runtime_code_root=str(ROOT),runtime_external_experiment_paths=False,
                            event_development_public_gt_used=True)
        (self.output/'effective_config.json').write_text(json.dumps(context.info,ensure_ascii=False,indent=2))

    def reset(self,video_meta):
        super().reset(video_meta)
        self.table_frames=[]
        self.pose_frames={}
        self.frame_size=None
        if self.wrists:torch.cuda.reset_peak_memory_stats(self.wrists.device)

    def process_frame(self,frame_rgb,frame_meta):
        if frame_meta['frame_id'] in self.config['table_sample_frames']:self.table_frames.append(frame_rgb.copy())
        self.frame_size=(frame_rgb.shape[1],frame_rgb.shape[0])
        if self.wrists:self.pose_frames[frame_meta['frame_id']]=cv2.resize(frame_rgb,(854,480))
        return super().process_frame(frame_rgb,frame_meta)

    def finish_video(self,video_meta):
        self.track.extend(self.stream.finish())
        if [p['frame_id'] for p in self.track]!=list(range(self.n_received)):
            raise RuntimeError('Exactly one track row per original frame required')
        bounds,table=self.locator.locate(self.table_frames)
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,
                       p['y'] if p['visible'] else np.nan,p['confidence']]
                      for p in self.track],dtype=float).reshape(-1,4)
        callback=(lambda candidates:self.wrists.filter(candidates,lambda ids:{fid:self.pose_frames[fid] for fid in ids},self.frame_size)) if self.wrists else None
        events,diagnostic=detect_events(a,bounds,self.mode,callback)
        diagnostic.update(video_id=video_meta.video_id,frames_received=self.n_received,
                          track_rows=len(self.track),table_bounds=bounds,table=table,
                          torch_peak_allocated_mib=torch.cuda.max_memory_allocated(self.predictor.device)/1024**2,
                          torch_peak_reserved_mib=torch.cuda.max_memory_reserved(self.predictor.device)/1024**2)
        if self.wrists:diagnostic.update(pose_device=str(self.wrists.device),pose_peak_allocated_mib=torch.cuda.max_memory_allocated(self.wrists.device)/1024**2)
        (self.output/f'{video_meta.video_id}_track.jsonl').write_text(''.join(json.dumps(p,allow_nan=False)+'\n' for p in self.track))
        (self.output/f'{video_meta.video_id}_events.json').write_text(json.dumps(dict(events=events,diagnostics=diagnostic),indent=2))
        return [Landing(frame_id=e['frame_id'],x=e['x'],y=e['y']) for e in events]
