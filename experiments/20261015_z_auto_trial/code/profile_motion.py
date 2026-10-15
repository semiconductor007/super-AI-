"""Check worker parallelism identity and cost on fixed existing images, no score."""
import sys,json,time,importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime,timezone,timedelta
import cv2,numpy as np
W=Path(sys.argv[1]);E=Path(__file__).resolve().parents[1];T=W/'experiments/z坐标相关处理汇总-张恒涛10.14'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
s=importlib.util.spec_from_file_location('motion_profile_fixed',T/'source/valley/motion_compensation_v2.py');M=importlib.util.module_from_spec(s);s.loader.exec_module(M);cfg=read(T/'records/motion_protocol_v2.json');cv2.setNumThreads(1)
tables={x['video_id']:x for x in read(W/'experiments/20261014_z_table_keypoints/runs/public_reference_combined_v001/all_results.json')['selected']};paths={x['video_id']:x['path'] for x in read(W/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')};jobs=[]
for vid in ['v000038','v000117']:
 ref=tables[vid];cap=cv2.VideoCapture(paths[vid]);images=[]
 while True:
  ok,im=cap.read()
  if not ok:break
  images.append(cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(960,540)))
 cap.release();corners=np.array(ref['table_xy_px'])[[0,1,4,5]];centroid=corners.mean(0);lo=np.maximum(corners.min(0)-[250,180],[0,100]);hi=np.minimum(corners.max(0)+[250,180],[1920,980]);mask=np.zeros((540,960),np.uint8);a=np.floor(lo/2).astype(int);b=np.ceil(hi/2).astype(int);mask[a[1]:b[1],a[0]:b[0]]=255
 sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.02,edgeThreshold=10,sigma=1.6);rkp,rdes=sift.detectAndCompute(images[ref['frame_id']],mask)
 for f in np.linspace(0,len(images)-1,12).astype(int).tolist():jobs.append((vid,f,images[f],mask,rkp,rdes,centroid))
def fit(job):
 vid,f,im,mask,rkp,rdes,centroid=job;cv2.setRNGSeed(cfg['seed']+f);sift=cv2.SIFT_create(nfeatures=2500,contrastThreshold=.02,edgeThreshold=10,sigma=1.6);kp,des=sift.detectAndCompute(im,mask);r=M.fit_frame(kp,des,rkp,rdes,centroid,cfg,cv2.BFMatcher(cv2.NORM_L2))
 def scalar(x):
  if isinstance(x,dict):return {k:scalar(v) for k,v in x.items()}
  if isinstance(x,list):return [scalar(v) for v in x]
  return x.item() if hasattr(x,'item') else x
 return dict(video_id=vid,frame_id=f,fit=scalar(r))
arms=[];outputs=[]
for workers in [1,4]:
 start=time.perf_counter()
 if workers==1:rows=[fit(j) for j in jobs]
 else:
  with ThreadPoolExecutor(max_workers=workers) as pool:rows=list(pool.map(fit,jobs))
 sec=time.perf_counter()-start;arms.append(dict(workers=workers,frames=len(rows),seconds=sec,frame_operations_per_second=len(rows)/sec));outputs.append(rows)
assert outputs[0]==outputs[1],'parallel changes registration outputs'
r=dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),arms=arms,registration_outputs_exact=True,opencv=cv2.__version__,timing_scope='Only sampled SIFT+BF+RANSAC, excludes video decode and all models; not competition FPS',new_network_forwards=0,event_score_used=False)
(E/'analysis/motion_parallelism.json').write_text(json.dumps(r,indent=2)+'\n',encoding='utf-8');print(json.dumps(r))
