"""B0 lifecycle with independent image geometry and local spatial fallback."""
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np
from core.types import Landing
from ..solution import Solution as OfficialSolution
from .table_geometry import extract_region
from .table_state import signature,changed,select

ROOT=Path(__file__).resolve().parent
BALL_SHA='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
TABLE_SHA='484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f'


class Solution(OfficialSolution):
    def __init__(self):
        self.config=json.loads((ROOT/'config.json').read_text(encoding='utf8'))
        self.output=None;self.locator=None

    def prepare(self,context):
        ball=ROOT.parent/'weights/ball.onnx'
        if hashlib.sha256(ball.read_bytes()).hexdigest()!=BALL_SHA:raise ValueError('Original ball weight required')
        if self.config['enabled']:
            weight=ROOT.parent/'weights/e06/table_epoch4.pth'
            if hashlib.sha256(weight.read_bytes()).hexdigest()!=TABLE_SHA:raise ValueError('Frozen table epoch4 required')
            from .table import TableLocator
            self.locator=TableLocator(weight,'cuda:0')
        super().prepare(context)
        self.output=Path(context.output_dir)/'diagnostics';self.output.mkdir(parents=True,exist_ok=True)
        context.info.update(e06_version='v002_geometry_prototype',e06_config=self.config,
                            e06_ball_sha256=BALL_SHA,e06_table_sha256=TABLE_SHA,
                            e06_module=str(Path(__file__).resolve()),e06_post_gate=True)

    def reset(self,meta):
        if (meta.fps,meta.width,meta.height)!=(25,1920,1080):raise ValueError('v002 supports official metadata only')
        super().reset(meta);self.meta=meta;self.baseline=[];self.images=[];self.cuts=[];self.previous=None
        self.processed=0;self.finished=False;self.event_diagnostics=None
        self.track=[]

    def process_frame(self,frame_rgb,frame_meta):
        f=frame_meta['frame_id']
        if self.finished or f!=self.processed:raise ValueError('Contiguous frames required')
        if (frame_meta['width'],frame_meta['height'])!=(self.meta.width,self.meta.height):raise ValueError('Changed dimensions')
        active=self.config['enabled'] and self.meta.n_frames/self.meta.fps<=self.config['max_video_seconds']
        if active:
            sig=signature(frame_rgb)
            if changed(self.previous,sig,self.config):self.cuts.append(f)
            self.previous=sig
            if f%self.config['sample_stride']==0 or f==self.meta.n_frames-1:
                w=self.config['thumbnail_width'];h=round(self.meta.height*w/self.meta.width)
                self.images.append((f,cv2.resize(frame_rgb,(w,h),interpolation=cv2.INTER_AREA)))
        previous_size=len(self.traj)
        self.baseline.extend(p.to_dict() for p in super().process_frame(frame_rgb,frame_meta))
        if len(self.traj)>previous_size:
            fid,x,y,conf=self.traj[-1];self.track.append(dict(processing_frame_id=fid,ball_frame_id=max(0,fid-1),x=x,y=y,conf=conf))
        self.processed+=1;return []

    def finish_video(self,meta):
        if self.finished:return []
        if meta.video_id!=self.meta.video_id or self.processed!=meta.n_frames:raise ValueError('Incomplete video')
        self.baseline.extend(p.to_dict() for p in super().finish_video(meta))
        samples=[];raw=[]
        for fid,image in self.images:
            _,table=self.locator.locate([image]);observations=table['observations']
            geometry=extract_region(image,observations,fid,self.config)
            scale=np.array([meta.width/image.shape[1],meta.height/image.shape[0]])
            if geometry['region'] is not None:
                geometry['region']=(np.asarray(geometry['region'])*scale).tolist()
                geometry['uncertainty_px']*=float(max(scale))
            # Full diagnostic proposals remain thumbnail coordinates; label
            # them explicitly, while runtime region and uncertainty are full HD.
            geometry['diagnostic_coordinate_space']=[image.shape[1],image.shape[0]]
            geometry['runtime_region_coordinate_space']=[meta.width,meta.height]
            samples.append(geometry)
            raw.append(dict(frame_id=fid,coordinate_space=[image.shape[1],image.shape[0]],observations=observations))
        selected,self.event_diagnostics=select(self.baseline,samples,self.cuts,meta,self.config)
        self.event_diagnostics.update(samples=samples,raw_table_observations=raw,accepted_ball_track=self.track,
                                      processed_frames=self.processed,initial_prefill='unchanged B0')
        self.finished=True
        if self.output is not None:
            (self.output/f'{meta.video_id}_events.json').write_text(json.dumps(self.event_diagnostics,indent=2)+'\n',encoding='utf8')
        return [Landing(**p) for p in selected]
