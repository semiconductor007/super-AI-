"""Research-only mask prior after the unchanged official event gate."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from core.types import Landing
from ..solution import Solution as OfficialSolution
from .segmenter import Segmenter,ONNX_SHA
from .surface import from_probability,signature,changed
from .state import select

ROOT=Path(__file__).resolve().parent
BALL_SHA='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'


class Solution(OfficialSolution):
    def __init__(self):
        self.config=json.loads((ROOT/'config.json').read_text(encoding='utf8'))
        self.output=None;self.segmenter=None
    def prepare(self,context):
        ball=ROOT.parent/'weights/ball.onnx'
        if hashlib.sha256(ball.read_bytes()).hexdigest()!=BALL_SHA:raise ValueError('Require original ball weight')
        if self.config['enabled']:
            self.segmenter=Segmenter(ROOT.parent/'weights/e06/table_surface.onnx')
        super().prepare(context)
        self.output=Path(context.output_dir)/'diagnostics';self.output.mkdir(parents=True,exist_ok=True)
        context.info.update(e06_module=str(Path(__file__).resolve()),e06_version='v003_surface_research',
            e06_config=self.config,e06_surface_sha256=ONNX_SHA,
            e06_licence_status='unresolved, not adopted for competition',
            e06_surface_providers=self.segmenter.providers if self.segmenter else [],e06_post_gate=True)
    def reset(self,meta):
        if (meta.fps,meta.width,meta.height)!=(25,1920,1080):raise ValueError('Official metadata required')
        super().reset(meta);self.meta=meta;self.processed=0;self.finished=False
        self.baseline=[];self.images=[];self.cuts=[];self.previous=None;self.track=[];self.event_diagnostics=None
    def process_frame(self,rgb,frame_meta):
        f=frame_meta['frame_id']
        if self.finished or f!=self.processed:raise ValueError('Contiguous frames before finish required')
        if (frame_meta['width'],frame_meta['height'])!=(self.meta.width,self.meta.height):raise ValueError('Changed dimensions')
        active=self.config['enabled'] and self.meta.n_frames/self.meta.fps<=self.config['max_video_seconds']
        if active:
            sig=signature(rgb)
            if changed(self.previous,sig,self.config):self.cuts.append(f)
            self.previous=sig
            if f%self.config['sample_stride']==0 or f==self.meta.n_frames-1:
                # Store the exact model input. An intermediate aspect-preserving
                # thumbnail would change pixels versus the verified probe.
                self.images.append((f,cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR)))
        old=len(self.traj);self.baseline.extend(p.to_dict() for p in super().process_frame(rgb,frame_meta))
        if len(self.traj)>old:
            fid,x,y,conf=self.traj[-1];self.track.append(dict(processing_frame_id=fid,ball_frame_id=max(0,fid-1),x=x,y=y,conf=conf))
        self.processed+=1;return []
    def finish_video(self,meta):
        if self.finished:return []
        if meta.video_id!=self.meta.video_id or self.processed!=meta.n_frames:raise ValueError('Incomplete video')
        self.baseline.extend(p.to_dict() for p in super().finish_video(meta));samples=[]
        scale=np.array([meta.width/640,meta.height/320])
        for fid,img in self.images:
            p=from_probability(img,self.segmenter.probability(img),fid,self.config)
            if p['region'] is not None:
                p['region']=(np.asarray(p['region'])*scale).tolist();p['uncertainty_px']*=float(max(scale))
            if p.get('proposal') is not None:p['proposal']=(np.asarray(p['proposal'])*scale).tolist()
            p['evidence_coordinate_space']=[640,320];p['region_coordinate_space']=[meta.width,meta.height]
            samples.append(p)
        selected,self.event_diagnostics=select(self.baseline,samples,self.cuts,meta,self.config)
        self.event_diagnostics.update(samples=samples,accepted_ball_track=self.track,processed_frames=self.processed,
            original_B0_gate=True,mask_holes_not_negative_evidence=True)
        self.finished=True
        if self.output is not None:
            (self.output/f'{meta.video_id}_events.json').write_text(json.dumps(self.event_diagnostics,indent=2)+'\n',encoding='utf8')
        return [Landing(**p) for p in selected]
