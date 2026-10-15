"""Independent complete candidate: automatic z primary plus fixed 2D gaps."""
import json,os
from pathlib import Path
import cv2,numpy as np
from core.types import Landing
from ..e05_gap_v001.solution import Solution as GapSolution
from .engine import Engine,fuse,scalar
ROOT=Path(__file__).resolve().parent
class Solution(GapSolution):
 output_mode='fusion'
 def prepare(self,context):
  super().prepare(context)
  import torch
  from .models import TableModel,ZModel
  self.runtime_config=json.loads((ROOT/'config.json').read_text());cv2.setNumThreads(1);torch.set_num_threads(4)
  self.auto_device='cuda:1' if torch.cuda.device_count()>1 else 'cuda:0';workers=min(self.runtime_config['motion_workers'],max(1,(os.cpu_count() or 1)//2))
  self.engine=Engine(TableModel(self.auto_device),ZModel(self.auto_device,self.runtime_config['z_batch_size']),workers);self.input_root=Path(context.input_dir)
  context.info.update(z_auto_module='v001',z_auto_manual_table_inputs=False,z_auto_output_mode=self.output_mode,z_auto_motion_workers=workers,z_auto_z_batch_size=self.runtime_config['z_batch_size'],z_auto_device=self.auto_device)
 def reset(self,meta):
  super().reset(meta);self.gray=[];self.references={};n=meta.n_frames;self.reference_frames={n//2,n//4,3*n//4,0,n-1};self.actual_fps=None
  if hasattr(self,'input_root'):
   path=self.input_root/meta.path;cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS);count=cap.get(cv2.CAP_PROP_FRAME_COUNT);cap.release()
   if np.isfinite(fps) and fps>0 and abs(count-n)<.5:self.actual_fps=float(fps)
 def process_frame(self,rgb,frame_meta):
  if rgb.shape[:2]!=(self.meta.height,self.meta.width):raise ValueError('Frame dimensions changed')
  self.gray.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(960,540)));f=frame_meta['frame_id']
  if f in self.reference_frames:self.references[f]=rgb.copy()
  return super().process_frame(rgb,frame_meta)
 def finish_video(self,meta):
  if self.finished:return []
  baseline=[p.to_dict() for p in super().finish_video(meta)];times=np.arange(meta.n_frames)/self.actual_fps if self.actual_fps else None
  primary,diag=self.engine.evaluate(self.gray,self.references,self.det.rows,meta,times);fused,additions=fuse(primary,baseline);output=primary if self.output_mode=='pure' else fused
  self.event_diagnostics['automatic_z']=dict(diag,current_2d=baseline,fusion_additions=additions,fused=fused,output_mode=self.output_mode,timestamp_source='CFR actual container frame rate; physical frame IDs unchanged',actual_container_fps=self.actual_fps)
  if self.output is not None:(self.output/f'{meta.video_id}_events.json').write_text(json.dumps(scalar(self.event_diagnostics),indent=2)+'\n',encoding='utf-8')
  self.gray=[];self.references={};return [Landing(**p) for p in output]
class PureSolution(Solution):
 output_mode='pure'
