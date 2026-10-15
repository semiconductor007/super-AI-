"""Independent complete candidate: automatic z primary plus fixed 2D gaps."""
import json,os,time
from pathlib import Path
import cv2,numpy as np
from core.types import Landing
from ..e05_gap_v001.solution import Solution as GapSolution
from .engine import Engine,fuse,scalar
from .streaming import VideoPipeline
ROOT=Path(__file__).resolve().parent
class Solution(GapSolution):
 output_mode='fusion'
 def prepare(self,context):
  super().prepare(context)
  import torch
  from .models import TableModel,ZModel
  self.runtime_config=json.loads((ROOT/'config.json').read_text());cv2.setNumThreads(1);torch.set_num_threads(4)
  self.auto_device='cuda:1' if torch.cuda.device_count()>1 else 'cuda:0';workers=min(self.runtime_config['motion_workers'],max(1,(os.cpu_count() or 1)//2))
  # Explicitly enabled only after the launcher verifies actual CPU quota and
  # competing tasks. Missing authorization keeps the original worker limit.
  self.finish_workers=int(os.environ.get('Z_AUTO_FINISH_WORKERS',str(workers)))
  if not workers<=self.finish_workers<=16:raise ValueError('Invalid Z_AUTO_FINISH_WORKERS')
  self.engine=Engine(TableModel(self.auto_device),ZModel(self.auto_device,self.runtime_config['z_batch_size']),workers);self.input_root=Path(context.input_dir)
  context.info.update(z_auto_module='v001',z_auto_acceleration_version='v006',z_auto_manual_table_inputs=False,z_auto_output_mode=self.output_mode,z_auto_motion_workers=workers,z_auto_finish_workers=self.finish_workers,z_auto_z_batch_size=self.runtime_config['z_batch_size'],z_auto_device=self.auto_device,z_auto_cv_threads=cv2.getNumThreads(),z_auto_torch_threads=torch.get_num_threads())
 def reset(self,meta):
  if getattr(self,'pipeline',None) is not None:self.pipeline.close()
  self.video_wall_started=time.perf_counter()
  super().reset(meta);self.gray=[];self.references={};self.cache_sec=0.;n=meta.n_frames;self.reference_frames={n//2,n//4,3*n//4,0,n-1};self.actual_fps=None
  if hasattr(self,'input_root'):
   path=self.input_root/meta.path;cap=cv2.VideoCapture(str(path));fps=cap.get(cv2.CAP_PROP_FPS);count=cap.get(cv2.CAP_PROP_FRAME_COUNT);cap.release()
   if np.isfinite(fps) and fps>0 and abs(count-n)<.5:self.actual_fps=float(fps)
  self.pipeline=VideoPipeline(self.engine.table,meta,self.engine.config,self.engine.workers,self.actual_fps is not None,getattr(self,'finish_workers',self.engine.workers))
 def process_frame(self,rgb,frame_meta):
  try:
   if rgb.shape[:2]!=(self.meta.height,self.meta.width):raise ValueError('Frame dimensions changed')
   started=time.perf_counter();self.gray.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(960,540)));f=frame_meta['frame_id']
   if f in self.reference_frames:self.references[f]=rgb.copy()
   self.cache_sec+=time.perf_counter()-started
   result=super().process_frame(rgb,frame_meta)
   self.pipeline.advance(self.gray,self.references,self.det.rows,f)
   return result
  except BaseException:
   self.pipeline.close();raise
 def finish_video(self,meta):
  if self.finished:return []
  started=time.perf_counter();output_dir=self.output
  # Parent layers calculate the same events, but only the outermost layer writes.
  try:
   self.output=None;baseline=[p.to_dict() for p in super().finish_video(meta)]
  except BaseException:
   self.pipeline.close();raise
  finally:self.output=output_dir
  parent_sec=time.perf_counter()-started;times=np.arange(meta.n_frames)/self.actual_fps if self.actual_fps else None
  try:
   prepared=self.pipeline.finish(self.gray,self.references,self.det.rows)
   primary,diag=self.engine.evaluate(self.gray,self.references,self.det.rows,meta,times,prepared=prepared)
  finally:self.pipeline.close()
  fused,additions=fuse(primary,baseline);output=primary if self.output_mode=='pure' else fused
  self.event_diagnostics['automatic_z']=dict(diag,current_2d=baseline,fusion_additions=additions,fused=fused,output_mode=self.output_mode,timestamp_source='CFR actual container frame rate; physical frame IDs unchanged',actual_container_fps=self.actual_fps)
  metrics=dict(acceleration_version='v006',image_cache_sec=self.cache_sec,parent_finish_sec=parent_sec,**diag['timings'],streaming=prepared['stream_metrics'],timing_scope='Registration lifetime overlaps decode/detection; worker sum is not wall time; full official inference includes finish and joins')
  if self.output is not None:
   stage=time.perf_counter();text=json.dumps(scalar(self.event_diagnostics),indent=2)+'\n';metrics['diagnostic_serialization_sec']=time.perf_counter()-stage;stage=time.perf_counter();(self.output/f'{meta.video_id}_events.json').write_text(text,encoding='utf-8');metrics['diagnostic_write_sec']=time.perf_counter()-stage
   try:
    import resource
    metrics['process_peak_rss_kib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
   except ImportError:metrics['process_peak_rss_kib']=None
   metrics['memory_scope']='Process high-water RSS on Linux, not isolated per-video incremental allocation'
   metrics['video_elapsed_before_performance_write_sec']=time.perf_counter()-self.video_wall_started
   (self.output/f'{meta.video_id}_performance.json').write_text(json.dumps(metrics,indent=2)+'\n',encoding='utf-8')
  self.runtime_metrics=metrics
  self.gray=[];self.references={};return [Landing(**p) for p in output]
class PureSolution(Solution):
 output_mode='pure'
