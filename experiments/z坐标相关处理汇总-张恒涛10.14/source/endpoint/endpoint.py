"""Fixed original-image streak endpoints, no annotations or learned model calls."""
from pathlib import Path
import sys, json, hashlib, math, time
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode = True
B=Path(__file__).resolve().parents[1]; ROOT=B.parents[1]
CTX=ROOT/'work/z_context_20261014'
sys.path.insert(0,str(ROOT/'work/official_visual_review_20261011/deps'))
import cv2
import numpy as np

C={'roi_size':192,'background_offsets':[-4,-2,2,4],'minimum_background_frames':3,
   'require_background_before_and_after':True,'positive_luminance_delta':12,
   'stability_deltas':[8,12,16],'maximum_saturation':.55,'minimum_component_pixels':6,
   'maximum_anchor_to_component_px':12,'maximum_anchor_to_centroid_px':24,
   'ambiguity_distance_px':3,'minimum_width_px':2,'maximum_width_px':18,
   'minimum_axis_ratio':2.5,'minimum_centerline_length_px':12,
   'minimum_longitudinal_occupancy':.75,'maximum_angle_deviation_degrees':45,
   'minimum_each_side_direction_points':2,'maximum_each_side_direction_points':3,
   'direction_time_radius_s':.16,'minimum_each_side_join_points':3,
   'minimum_velocity_change_px_per_frame':3,'maximum_join_time_frames':1,
   'minimum_endpoint_improvement_over_anchor_px':2,'minimum_endpoint_preference_px':2}

def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(p),'sha256':sha(p)}
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def frozen(r):assert sha(r['path'])==r['sha256'],r['path'];return read(r['path'])
def serial(x):
 if isinstance(x,np.ndarray):return x.tolist()
 if isinstance(x,np.generic):return x.item()
 if isinstance(x,dict):return {k:serial(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [serial(v) for v in x]
 return x

def freeze():
 old=read(CTX/'protocols/context.json')
 p={'created_at':now(),'version':'streak-coordinate-v1','parameters':C,
    'streams':['baseline','protected_additions'],'arms':['center','forward_endpoint','join_guided_endpoint'],
    'primary_arm':'join_guided_endpoint','forward_arm':'fixed directional-end ablation, not presumed contact truth',
    'coordinates_only':True,'event_frames_counts_and_order_unchanged':True,'training':False,'new_detector_inference':False,
    'no_GT_parsed_by_generator':True,'no_parameter_search':True,'no_new_arm_after_results':True,
    'source_context_protocol':ref(CTX/'protocols/context.json'),
    'source_predictions':{s:ref(CTX/'runs/predictions'/f'{s}.jsonl') for s in ['baseline','protected_additions']},
    'inputs':old['inputs'],'evaluation_files':old['evaluation_files'],'code':ref(Path(__file__)),
    'scoring_success':'On primary fixed stream reduce fixed temporal-pair mean position error without median deterioration or loss of TP/neutral status. Secondary stream exploratory; no per-video routing or GT endpoint selection.',
    'measurement':{'foreground':'RGB luminance(current)-median RGB background luminance >= delta; saturation <= .55; common valid warp support; 8 connected, no morphology',
      'component_choice':'within12px nearest pixel to original anchor; sort distance, centroid distance, first raster index; ambiguity <=3px rejected',
      'axis':'unweighted PCA of binary foreground support; canonical x-positive eigenvector',
      'endpoints':'1% and99% axial support quantiles each shrunk inward by half the perpendicular 5%..95% width; approximate center-trajectory endpoints',
      'shape':'reject support at ROI or valid-warp boundary (1px eroded valid mask); axis ratio>=2.5; width2..18px; corrected axial length>=12px; occupancy>=.75; 3 axial thirds median transverse spread <= max(2,width/2)',
      'stability':'same selection at delta8,12,16; all valid, each endpoint and centroid change <=max(3,primary_width/2); fixed QC, never choose best threshold'},
    'background':'nearest fixed ±2,±4 physical frames; at least3 including both sides. Moving4 use cached accepted H into current frame, missing/rejected H excluded; old10 retain prior static-camera assumption.',
    'direction':'nearest at most3 real confident official observations before/after, exclude center, radius.16s actual PTS; each>=2. Fit position vs time in current image coordinates. Both sides must align with the same PCA-axis direction within45deg, otherwise original-coordinate fallback.',
    'join':'each side>=3 observations; fit RMS<=max(4,width/2)px. Minimize squared distance of two time lines at shared tau. Velocity difference*median_dt>=3px; |tau|<=median_dt without clipping; mismatch<=max(8,width)px; joined point within96px of anchor. Choose endpoint nearest join only if endpoint preference>2px and improvement over original anchor>2px.',
    'unknown':'original coordinate fallback, no event removal; failed extraction cannot silently filter FP',
    'limits':['Public development data; no independent external score.','Source events retain manual table geometry from prior z experiment.',
      'Ball-support endpoints and trajectory join are proxies, not calibrated shutter timing or physical contact ground truth.',
      'Frame-to-frame registration does not remove within-exposure camera blur.','Real ball radius/PSF may differ from width-based correction.']}
 dump(B/'protocols/endpoint.json',p);print('frozen',sha(B/'protocols/endpoint.json'),flush=True)

def luminance(a):return np.asarray(a,dtype=float)@np.array([.2126,.7152,.0722])

def component_measure(rgb,bg,valid,anchor,delta):
 a=np.asarray(rgb,float);res=luminance(a)-luminance(bg)
 sat=(a.max(2)-a.min(2))/np.maximum(a.max(2),1)
 mask=(res>=delta)&(sat<=C['maximum_saturation'])&valid
 n,labels,stats,centroids=cv2.connectedComponentsWithStats(mask.astype('uint8'),8)
 candidates=[];h,w=mask.shape
 for lab in range(1,n):
  if stats[lab,cv2.CC_STAT_AREA]<C['minimum_component_pixels']:continue
  yy,xx=np.where(labels==lab);xy=np.c_[xx,yy].astype(float)
  dist=float(np.linalg.norm(xy-anchor,axis=1).min());cd=float(np.linalg.norm(centroids[lab]-anchor))
  if dist<=C['maximum_anchor_to_component_px']:candidates.append((dist,cd,int((yy*w+xx).min()),lab,xy))
 candidates.sort(key=lambda z:z[:3])
 rec={'delta':delta,'nearby_components':len(candidates),'candidate_distances':[[c[0],c[1]] for c in candidates]}
 if not candidates:return {**rec,'status':'no_component'},np.zeros_like(mask)
 dist,cd,_,lab,xy=candidates[0];selected=labels==lab
 rec.update(anchor_component_distance_px=dist,anchor_centroid_distance_px=cd,area=int(len(xy)))
 if len(candidates)>1 and candidates[1][0]-dist<=C['ambiguity_distance_px']:return {**rec,'status':'ambiguous_components'},selected
 if cd>C['maximum_anchor_to_centroid_px']:return {**rec,'status':'centroid_far'},selected
 if np.any((xy[:,0]==0)|(xy[:,0]==w-1)|(xy[:,1]==0)|(xy[:,1]==h-1)):return {**rec,'status':'crop_border'},selected
 valid_interior=cv2.erode(valid.astype('uint8'),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
 if not np.all(valid_interior[selected]):return {**rec,'status':'warp_border'},selected
 centroid=xy.mean(0);cov=np.cov(xy,rowvar=False,bias=True)+np.eye(2)/12
 eig,vec=np.linalg.eigh(cov);axis=vec[:,-1]
 if axis[0]<0 or (axis[0]==0 and axis[1]<0):axis=-axis
 perp=np.array([-axis[1],axis[0]]);s=(xy-centroid)@axis;t=(xy-centroid)@perp
 lo,hi=np.quantile(s,[.01,.99]);tlo,thi=np.quantile(t,[.05,.95]);width=float(thi-tlo+1)
 radius=width/2;start=centroid+axis*(lo+radius);end=centroid+axis*(hi-radius)
 length=float(hi-lo-2*radius);ratio=float(math.sqrt(eig[-1]/eig[0]))
 bins=np.floor(s-lo).astype(int);inside=(s>=lo)&(s<=hi)
 occupancy=float(len(np.unique(bins[inside]))/max(1,math.floor(hi-lo)+1))
 medians=[]
 for j in range(3):
  z=t[(s>=lo+(hi-lo)*j/3)&(s<=lo+(hi-lo)*(j+1)/3)]
  if len(z):medians.append(float(np.median(z)))
 curvature=max(medians)-min(medians) if len(medians)==3 else 1e9
 rec.update(centroid=centroid,axis=axis,width_px=width,axis_ratio=ratio,length_px=length,
            endpoints=np.array([start,end]),axial_quantiles=[lo,hi],half_width_correction_px=radius,
            occupancy=occupancy,transverse_medians=medians,curvature_proxy_px=curvature)
 gates={'width':C['minimum_width_px']<=width<=C['maximum_width_px'],'elongated':ratio>=C['minimum_axis_ratio'],
        'length':length>=C['minimum_centerline_length_px'],'occupancy':occupancy>=C['minimum_longitudinal_occupancy'],
        'straight':curvature<=max(2,width/2)}
 rec.update(gates=gates,status='measured' if all(gates.values()) else 'shape_rejected')
 return serial(rec),selected

def measure(rgb,bg,valid,anchor):
 ms={};masks={}
 for delta in C['stability_deltas']:ms[str(delta)],masks[delta]=component_measure(rgb,bg,valid,anchor,delta)
 primary=ms['12'];out={'measurements':ms}
 if primary['status']!='measured':return {**out,'status':primary['status']},masks[12]
 ep=np.array(primary['endpoints']);centroid=np.array(primary['centroid']);tol=max(3,primary['width_px']/2)
 checks=[]
 for delta in [8,16]:
  m=ms[str(delta)]
  if m['status']!='measured':checks.append({'delta':delta,'pass':False,'reason':m['status']});continue
  endpoints=np.asarray(m['endpoints']);direct=np.linalg.norm(endpoints-ep,axis=1).max();reverse=np.linalg.norm(endpoints[::-1]-ep,axis=1).max()
  error=float(min(direct,reverse));ce=float(np.linalg.norm(np.array(m['centroid'])-centroid))
  checks.append({'delta':delta,'endpoint_shift_px':error,'centroid_shift_px':ce,'pass':error<=tol and ce<=tol})
 out.update(stability_tolerance_px=tol,stability_checks=checks)
 return {**out,'status':'accepted' if all(c['pass'] for c in checks) else 'threshold_unstable'},masks[12]

def fit_side(points,center_time):
 ts=np.array([p['time']-center_time for p in points]);xy=np.array([p['xy'] for p in points])
 coef=np.linalg.lstsq(np.c_[np.ones(len(ts)),ts],xy,rcond=None)[0]
 residual=np.linalg.norm(np.c_[np.ones(len(ts)),ts]@coef-xy,axis=1)
 return {'intercept':coef[0].tolist(),'velocity':coef[1].tolist(),'rms_px':float(np.sqrt(np.mean(residual**2))),'points':points}

def choose_coordinates(anchor,ends,axis,width,trajectory,dt):
 out={a:{'xy':anchor.tolist(),'coordinate_status':'fallback','fallback_reason':'direction_support'} for a in ['forward_endpoint','join_guided_endpoint']}
 before=trajectory['before'];after=trajectory['after']
 if len(before)<2 or len(after)<2:return out,{'status':'direction_support'}
 fi=fit_side(before,trajectory['center_time']);fo=fit_side(after,trajectory['center_time'])
 va=np.array(fi['velocity']);vb=np.array(fo['velocity']);mean=(va+vb)/2
 ax=np.array(axis)
 if mean@ax<0:ax=-ax
 signed=[float(v@ax/max(np.linalg.norm(v),1e-12)) for v in [va,vb]]
 diag={'incoming':fi,'outgoing':fo,'oriented_axis':ax.tolist(),'direction_cosines':signed,'nominal_dt_s':dt}
 if min(signed)<math.cos(math.radians(C['maximum_angle_deviation_degrees'])):
  return {a:{**r,'fallback_reason':'direction_disagreement'} for a,r in out.items()},{**diag,'status':'direction_disagreement'}
 projected=(ends-anchor)@ax;forward=ends[int(np.argmax(projected))]
 out['forward_endpoint']={'xy':forward.tolist(),'coordinate_status':'changed','fallback_reason':None}
 reason=None
 if min(len(before),len(after))<3:reason='join_support'
 elif max(fi['rms_px'],fo['rms_px'])>max(4,width/2):reason='line_fit_residual'
 dv=va-vb;delta=np.array(fi['intercept'])-np.array(fo['intercept'])
 diag['velocity_change_px_per_frame']=float(np.linalg.norm(dv)*dt)
 if reason is None and np.linalg.norm(dv)*dt<C['minimum_velocity_change_px_per_frame']:reason='join_ill_conditioned'
 if reason is None:
  tau=float(-delta@dv/(dv@dv));pa=np.array(fi['intercept'])+va*tau;pb=np.array(fo['intercept'])+vb*tau
  point=(pa+pb)/2;gap=float(np.linalg.norm(pa-pb));diag.update(join_time_offset_s=tau,join_point=point.tolist(),join_mismatch_px=gap)
  distances=np.linalg.norm(ends-point,axis=1);index=int(np.argmin(distances));base_distance=float(np.linalg.norm(anchor-point))
  diag.update(endpoint_distances_to_join=distances.tolist(),anchor_distance_to_join=base_distance,selected_endpoint_index=index)
  if abs(tau)>C['maximum_join_time_frames']*dt:reason='join_time_outside'
  elif gap>max(8,width):reason='join_mismatch'
  elif base_distance>C['roi_size']/2:reason='join_too_far'
  elif abs(distances[0]-distances[1])<=C['minimum_endpoint_preference_px']:reason='endpoint_ambiguous'
  elif base_distance-distances[index]<=C['minimum_endpoint_improvement_over_anchor_px']:reason='center_not_worse'
  else:out['join_guided_endpoint']={'xy':ends[index].tolist(),'coordinate_status':'changed','fallback_reason':None}
 if reason:out['join_guided_endpoint']['fallback_reason']=reason
 return out,{**diag,'status':reason or 'join_accepted'}

def run():
 pp=B/'protocols/endpoint.json';p=read(pp);assert p['parameters']==C;assert sha(__file__)==p['code']['sha256']
 frozen(p['source_context_protocol']);streams={}
 for s,r in p['source_predictions'].items():assert sha(r['path'])==r['sha256'];streams[s]=rows(r['path'])
 union={}
 for events in streams.values():
  for e in events:
   key=(e['video_id'],e['frame_id']);assert key not in union or union[key]==e;union[key]=e
 allrecords={};source_checks=[];start=time.perf_counter()
 for vid,inp in p['inputs'].items():
  events=[e for (v,f),e in sorted(union.items()) if v==vid]
  if not events:continue
  src=inp['official_source'];meta=src['meta'];assert (meta['width'],meta['height'])==(1920,1080)
  for name in ['track','receipt','video']:
   r=src['inputs'][name];assert sha(r['path'])==r['sha256'];source_checks.append(r)
  track=rows(src['inputs']['track']['path']);detrec=read(src['inputs']['receipt']['path'])
  assert detrec['model_sha256']=='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
  ext=frozen(inp['extended']);old=frozen(inp['old_window'])
  original=old if ext['source']=='same_old_cached_prediction' else ext
  ts=np.array(original['source_pts_s']);dt=float(np.median(np.diff(ts)));moving='motion' in inp
  if moving:
   motion=frozen(inp['motion']);Hs={r['frame_id']:np.array(r['H_source_to_reference']) for r in motion['frames'] if r['status']=='accepted'}
  else:Hs={i:np.eye(3) for i in range(len(track))}
  requests={};prepared={}
  for e in events:
   f=e['frame_id'];anchor=np.array([e['x'],e['y']]);assert track[f]['x']==e['x'] and track[f]['y']==e['y']
   x0=round(e['x'])-96;y0=round(e['y'])-96;translation=np.array([[1.,0,-x0],[0,1,-y0],[0,0,1]])
   rec={'video_id':vid,'frame_id':f,'anchor':anchor.tolist(),'crop_xyxy':[x0,y0,x0+192,y0+192],
        'moving_input':moving,'patches':{},'background_frames':[]}
   prepared[f]=rec
   requests.setdefault(f,[]).append((f,'center',translation))
   if f not in Hs:rec['input_failure']='center_registration_unknown';continue
   to_current=np.linalg.inv(Hs[f])
   for offset in C['background_offsets']:
    j=f+offset
    if 0<=j<len(track) and j in Hs:
     rec['background_frames'].append(j);requests.setdefault(j,[]).append((f,str(j),translation@to_current@Hs[j]))
   validframes=[i for i,t in enumerate(track) if t['visible'] and t['confidence']>=.75 and i in Hs and abs(ts[i]-ts[f])<=.16+1e-9]
   before=[i for i in validframes if i<f][-3:];after=[i for i in validframes if i>f][:3]
   point=lambda j:(to_current@Hs[j]@np.array([track[j]['x'],track[j]['y'],1.]))[:2].tolist()
   rec['trajectory']={'center_time':float(ts[f]),'before':[{'frame_id':j,'time':float(ts[j]),'xy':point(j)} for j in before],
                      'after':[{'frame_id':j,'time':float(ts[j]),'xy':point(j)} for j in after]}
  cap=cv2.VideoCapture(src['inputs']['video']['path']);i=0
  while True:
   ok,bgr=cap.read()
   if not ok:break
   if i in requests:
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);ones=np.ones(rgb.shape[:2],np.uint8)
    for f,role,H in requests[i]:
     patch=cv2.warpPerspective(rgb,H,(192,192),flags=cv2.INTER_LINEAR)
     valid=cv2.warpPerspective(ones,H,(192,192),flags=cv2.INTER_NEAREST)>0
     prepared[f]['patches'][role]=(patch,valid)
   i+=1
  cap.release();assert i==meta['n_frames'],(vid,i,meta['n_frames'])
  for f,rec in prepared.items():
   patches=rec.pop('patches');center,valid=patches['center'];bgframes=rec['background_frames']
   patchdir=B/'runs/patches';patchdir.mkdir(parents=True,exist_ok=True);key=f'{vid}_f{f:04d}'
   patchpath=patchdir/(key+'.npz');arrays={}
   for role,(im,v) in patches.items():arrays['rgb_'+role]=im;arrays['valid_'+role]=v
   with patchpath.open('xb') as z:np.savez_compressed(z,**arrays)
   rec['patch_file']=ref(patchpath);rec['arms']={'center':{'xy':rec['anchor'],'coordinate_status':'center','fallback_reason':None}}
   failure=rec.get('input_failure')
   if len(bgframes)<3 or not any(j<f for j in bgframes) or not any(j>f for j in bgframes):failure=failure or 'background_support'
   mask=np.zeros((192,192),bool)
   if not failure:
    bg=np.median(np.stack([patches[str(j)][0] for j in bgframes]),axis=0)
    common=valid&np.logical_and.reduce([patches[str(j)][1] for j in bgframes])
    anchor=np.array(rec['anchor']);origin=np.array(rec['crop_xyxy'][:2]);measurement,mask=measure(center,bg,common,anchor-origin)
    rec['measurement']=measurement
    if measurement['status']!='accepted':failure=measurement['status']
    else:
     primary=measurement['measurements']['12'];ends=np.array(primary['endpoints'])+origin
     rec['endpoints_original_image']=ends.tolist()
     selected,diag=choose_coordinates(anchor,ends,primary['axis'],primary['width_px'],rec['trajectory'],dt)
     rec['arms'].update(selected);rec['direction_and_join']=diag
   if failure:
    for a in ['forward_endpoint','join_guided_endpoint']:rec['arms'][a]={'xy':rec['anchor'],'coordinate_status':'fallback','fallback_reason':failure}
   for a,r in rec['arms'].items():
    if not (0<=r['xy'][0]<meta['width'] and 0<=r['xy'][1]<meta['height']):rec['arms'][a]={'xy':rec['anchor'],'coordinate_status':'fallback','fallback_reason':'output_outside_image'}
   rec['nominal_dt_s']=dt;rec['protocol_sha256']=sha(pp)
   dest=B/'runs/events'/(key+'.json');dump(dest,serial(rec));allrecords[vid,f]=rec
  print(vid,len(events),'done',flush=True)
 preds={};coverage={}
 for stream,events in streams.items():
  for arm in p['arms']:
   name=stream+'_'+arm;out=[];counts={}
   for e in events:
    m=allrecords[e['video_id'],e['frame_id']]['arms'][arm]
    out.append({**e,'x':m['xy'][0],'y':m['xy'][1]});s=m['coordinate_status'];counts[s]=counts.get(s,0)+1
   path=B/'runs/predictions'/(name+'.jsonl');path.parent.mkdir(parents=True,exist_ok=True)
   with path.open('x') as f:
    for e in out:f.write(json.dumps(e)+'\n')
   preds[name]={**ref(path),'n':len(out)};coverage[name]=counts
 dump(B/'runs/receipt.json',{'status':'complete','created_at':now(),'protocol_sha256':sha(pp),'code_sha256':sha(__file__),
      'event_count_union':len(allrecords),'prediction_files':preds,'coverage':coverage,
      'event_files':[ref(q) for q in sorted((B/'runs/events').glob('*.json'))],
      'verified_source_files':source_checks,'GT_parsed':False,'elapsed_seconds':time.perf_counter()-start,
      'timing_scope':'decodes saved videos for fixed events; original ball/z inference excluded; no competition speed score'})
 print(json.dumps({'complete':True,'coverage':coverage},ensure_ascii=False),flush=True)

if __name__=='__main__':{'freeze':freeze,'run':run}[sys.argv[1]]()
