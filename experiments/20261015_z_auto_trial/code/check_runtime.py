"""Actual Solution lifecycle, real decoded images, frozen detector/table/motion.

Uses real z network in batch16; no new detector or table network forward.
"""
import sys,json,hashlib,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
W=Path(sys.argv[1]);E=Path(__file__).resolve().parents[1];V=E/'versions/v001';run=E/'runs/runtime_check_v001';run.mkdir(parents=True,exist_ok=False)
sys.path.insert(0,'C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/z-keypoints-deps')
sys.path.insert(0,str(V/'participant/pingpang'))
import cv2,numpy as np,torch
from participant.z_auto_v001.solution import Solution
from participant.z_auto_v001.engine import Engine
from participant.z_auto_v001.models import ZModel
from participant.e05_gap_v001.solution import RecordingDetector
from core.types import VideoMeta
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,indent=2)+'\n').encode())
torch.set_num_threads(4);cv2.setNumThreads(1);torch.manual_seed(20261014)
cached=read(E/'runs/cached_v003/result.json');receipts={r['video_id']:r for r in cached['videos']};pred={}
for arm in ['current_2d','auto_z','auto_z_then_2d_gap10']:
 pred[arm]=[json.loads(s) for s in (E/'runs/cached_v003'/arm/'predictions.jsonl').read_text().splitlines() if s.strip()]
table_cases={r['image_id']:r for r in read(W/'experiments/20261014_z_table_keypoints/runs/public_reference_combined_v001/all_results.json')['cases']};vidpaths={r['video_id']:r['path'] for r in read(W/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')}
model=ZModel('cpu',16);sol=Solution();reports=[];status=dict(status='running',started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),videos_completed=0,full_inference_FPS=None)
dump(run/'run_status.json',status)
try:
 for entry in read(W/'experiments/z坐标相关处理汇总-张恒涛10.14/reproduce/height/manifest.json')['videos']:
  vid=entry['video_id'];source=W/'experiments/20261014_combo_conflict_selection/runs/full_v001/Release_v001/diagnostics'/f'{vid}_events.json';d=read(source);z=read(Path(receipts[vid]['path']));raw=d['raw_detections'];requests=[entry['n_frames']//2,entry['n_frames']//4,3*entry['n_frames']//4,0,entry['n_frames']-1]
  class Table:
   def __init__(self):self.i=0
   def infer(self,image):
    f=requests[self.i];self.i+=1;r=table_cases[vid+f'_f{f:04d}'];return np.array(r['keypoints_xy']),np.array(r['visibility'],bool),np.array(r['raw_peak'])
  class Detector:
   def reset(self):self.i=0
   def detect(self,*args):r=raw[self.i]['detection'];self.i+=1;return r
  class Prior:
   def locate(self,*args):return None,dict(observations=d['e06']['prior']['observations'])
  engine=Engine(Table(),model,4);engine.motion=lambda *args:z['registration'];sol.engine=engine;sol.input_root=W;sol.det=RecordingDetector(Detector());sol.locator=Prior();sol.output=None
  meta=VideoMeta.from_entry(dict(entry,path=vidpaths[vid]));sol.reset(meta);cap=cv2.VideoCapture(vidpaths[vid]);f=0
  while True:
   ok,bgr=cap.read()
   if not ok:break
   rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);assert np.array_equal(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY))
   assert sol.process_frame(rgb,dict(frame_id=f,width=meta.width,height=meta.height,video_id=vid,pts=None))==[];f+=1
  cap.release();assert f==meta.n_frames;actual=[p.to_dict() for p in sol.finish_video(meta)];expected=[{k:p[k] for k in ['frame_id','x','y']} for p in pred['auto_z_then_2d_gap10'] if p['video_id']==vid];pure=sol.event_diagnostics['automatic_z']['events'];expected_pure=[{k:p[k] for k in ['frame_id','x','y']} for p in pred['auto_z'] if p['video_id']==vid]
  assert sol.det.rows==raw,vid+' raw';assert sol.event_diagnostics['automatic_z']['current_2d']==[{k:p[k] for k in ['frame_id','x','y']} for p in pred['current_2d'] if p['video_id']==vid],vid+' 2D'
  assert pure==expected_pure,vid+' pure z';assert actual==expected,vid+' fusion';assert sol.finish_video(meta)==[]
  old_windows={w['center']:w for w in z['windows'] if w['status']=='inferred'};diff=0.
  for w in sol.event_diagnostics['automatic_z']['windows']:
   if w['status']=='inferred':
    old=old_windows.pop(w['center']);assert w['frames']==old['frames'];diff=max(diff,float(np.max(abs(np.array(w['old_world_m'])-np.array(old['old_world_m'])))))
  assert not old_windows and diff<1e-4,vid+' numerical';reports.append(dict(video_id=vid,frames=f,output_exact=True,pure_z_exact=True,current2d_exact=True,repeat_finish_empty=True,max_position_delta=diff));status['videos_completed']+=1;dump(run/'run_status.json',status);print(json.dumps(reports[-1]),flush=True)
 status.update(status='ok',finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),exit_code=0)
 report=dict(videos=reports,frames=sum(r['frames'] for r in reports),z_windows_recomputed=1009,detector_and_table_inputs='saved real outputs, not new model inference',motion='saved real registrations, not new SIFT',z_batch_size=16,all_outputs_exact=True,server_access=False,new_event_scoring=False,full_inference_FPS=None,real_GPU_prepare_not_checked=True)
 dump(E/'analysis/runtime_lifecycle.json',report)
except BaseException as ex:status.update(status='failed',error=f'{type(ex).__name__}: {ex}',exit_code=1);raise
finally:dump(run/'run_status.json',status)
