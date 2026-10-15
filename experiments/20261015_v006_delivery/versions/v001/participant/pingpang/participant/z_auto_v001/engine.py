"""Fixed automatic reference, image registration, z events and gap fusion."""
import json,os,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import cv2,numpy as np
from .quality import quality
from .motion_math import fit_frame
ROOT=Path(__file__).resolve().parent
def scalar(x):
 if isinstance(x,dict):return {k:scalar(v) for k,v in x.items()}
 if isinstance(x,list):return [scalar(v) for v in x]
 return x.item() if hasattr(x,'item') else x
def register_frames(gray,reference,table_xy,config,workers,frame_ids=None):
 frames=list(range(len(gray))) if frame_ids is None else sorted(set(frame_ids)|{reference})
 if any(f<0 or f>=len(gray) for f in frames):raise ValueError('Registration frame outside video')
 corners=np.asarray(table_xy)[[0,1,4,5]];centroid=corners.mean(0);lo=np.maximum(corners.min(0)-[250,180],[0,100]);hi=np.minimum(corners.max(0)+[250,180],[1920,980]);mask=np.zeros((540,960),np.uint8);a=np.floor(lo/2).astype(int);b=np.ceil(hi/2).astype(int);mask[a[1]:b[1],a[0]:b[0]]=255
 def sift():return cv2.SIFT_create(nfeatures=2500,contrastThreshold=.02,edgeThreshold=10,sigma=1.6)
 kp,des=sift().detectAndCompute(gray[reference],mask)
 def one(f):
  cv2.setRNGSeed(config['seed']+f)
  if f==reference:r=dict(status='accepted',reason='reference_identity',H_source_to_reference=np.eye(3).tolist())
  else:
   current_kp,current_des=sift().detectAndCompute(gray[f],mask);r=fit_frame(current_kp,current_des,kp,des,centroid,config,cv2.BFMatcher(cv2.NORM_L2))
  # Dense heldout point arrays are optional audit data, not runtime selection.
  r.pop('validation_matches',None);return dict(frame_id=f,**scalar(r))
 if workers==1:return [one(f) for f in frames]
 with ThreadPoolExecutor(max_workers=workers) as pool:return list(pool.map(one,frames))
def fuse(primary,secondary):
 out=[dict(p) for p in primary];additions=[]
 for p in sorted(secondary,key=lambda x:x['frame_id']):
  if all(abs(p['frame_id']-q['frame_id'])>=10 for q in out):out.append(dict(p));additions.append(dict(p))
 return sorted(out,key=lambda p:p['frame_id']),additions
class Engine:
 def __init__(self,table,z,workers):
  self.table=table;self.z=z;self.workers=workers;self.motion=register_frames;self.config=json.loads((ROOT/'motion_config.json').read_text())
 def evaluate(self,gray,references,raw,meta,times,prepared=None):
  started=time.perf_counter();timing={};n=meta.n_frames;requests=list(dict.fromkeys([n//2,n//4,3*n//4,0,n-1]));review=[];chosen=None
  if prepared is None:
   for f in requests:
    xy,visible,peak=self.table.infer(references[f]);qc=quality(xy,visible,meta.width,meta.height);review.append(dict(frame_id=f,keypoints_xy=xy.tolist(),visibility=visible.astype(int).tolist(),raw_peak=peak.tolist(),geometry=qc))
    if qc['usable']:chosen=review[-1];break
   timing['table_reference_sec']=time.perf_counter()-started
  else:
   review,chosen=prepared['review'],prepared['chosen'];timing['table_reference_sec']=prepared['table_reference_sec']
  diag=dict(reference_review=review,reference_frame=None,registration=[],windows=[],candidates=[],events=[],workers=self.workers,timings=timing,acceleration_version='v006')
  if prepared is not None:diag['streaming']=prepared['stream_metrics']
  if chosen is None:diag['status']='unknown_automatic_reference';return [],diag
  if times is None:diag['status']='unknown_video_timestamps';return [],diag
  if len(gray)!=n or len(times)!=n:raise ValueError('Incomplete video inputs')
  if not np.isfinite(times).all() or not np.all(np.diff(times)>0):raise ValueError('Non-monotonic video timestamps')
  xy=chosen['keypoints_xy'];diag['reference_frame']=chosen['frame_id'];tr=[None]*n
  for r in raw:
   f=r['observed_frame_id']
   if not r['center_is_padding'] and 0<=f<n:tr[f]=r['detection']
  requested=[f for f,q in enumerate(tr) if q is not None and q['conf']>=.75]
  if prepared is None:
   stage=time.perf_counter();reg=self.motion(gray,chosen['frame_id'],xy,self.config,self.workers,frame_ids=requested);timing['registration_sec']=time.perf_counter()-stage
  else:
   reg=prepared['registration'];assert [r['frame_id'] for r in reg]==sorted(set(requested)|{chosen['frame_id']}),'Streaming registration frame set mismatch'
   timing['registration_sec']=prepared['stream_metrics']['registration_lifetime_sec']
  diag['registration']=reg;diag['registration_requested_frames']=len(set(requested)|{chosen['frame_id']});diag['registration_skipped_frames']=n-diag['registration_requested_frames'];good={r['frame_id']:np.asarray(r['H_source_to_reference']) for r in reg if r['status']=='accepted'}
  stage=time.perf_counter()
  fs=[f for f,q in enumerate(tr) if q is not None and q['conf']>=.75 and f in good];warped={f:(good[f]@np.array([tr[f]['x'],tr[f]['y'],1.]))[:2] for f in fs};windows=[]
  for f,q in enumerate(tr):
   if q is None or q['conf']<.75:continue
   ff=[g for g in fs if abs(times[g]-times[f])<=.16+1e-9];r=dict(center=f,frames=ff)
   if f not in good:r['status']='unknown_registration'
   elif len(ff)<5 or ff.index(f)<2 or len(ff)-ff.index(f)-1<2:r['status']='unknown_observation_support'
   else:r['status']='inferred';windows.append(dict(record=r,xy=[warped[g] for g in ff],times=times[ff],frames=ff))
   diag['windows'].append(r)
  timing['window_build_sec']=time.perf_counter()-stage;stage=time.perf_counter()
  positions=self.z.predict(windows,xy,chosen['visibility'],meta.width,meta.height)
  timing['z_predict_sec']=time.perf_counter()-stage;stage=time.perf_counter()
  if len(positions)!=len(windows):raise ValueError('Model output window count')
  for w,old in zip(windows,positions):
   r=w['record'];f=r['center'];k=w['frames'].index(f);z=old[:,2]-.02;valley=bool(z[k]-z[k-2]<0<z[k+2]-z[k] and z[k]<=z[k-1] and z[k]<z[k+1]);r.update(z_bottom_m=z.tolist(),old_world_m=old.tolist(),center_is_valley=valley)
   if valley:diag['candidates'].append(dict(frame_id=f,x=tr[f]['x'],y=tr[f]['y'],z_bottom_m=float(z[k]),old_xyz_m=old[k].tolist(),height_pass=bool(abs(z[k])<=.05),xy_pass=bool(0<=old[k,0]<=1.525 and 0<=old[k,1]<=2.74)))
  events=[]
  for c in diag['candidates']:
   if c['height_pass'] and c['xy_pass'] and (not events or c['frame_id']-events[-1]['frame_id']>=10):events.append({k:c[k] for k in ['frame_id','x','y']})
  diag.update(status='automatic_reference_evaluated',events=events,inferred_windows=len(windows),accepted_registration_frames=len(good));timing['event_selection_sec']=time.perf_counter()-stage;return events,diag
