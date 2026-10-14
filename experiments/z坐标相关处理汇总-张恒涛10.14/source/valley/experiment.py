"""Fixed 2x2 diagnostic experiment: absolute-height gate and camera coverage.

No event annotations are read. Uses original official ball xy for every emitted
coordinate. Motion transforms are fit solely to image features before inference.
"""
from pathlib import Path
import sys,json,hashlib,time
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parents[1];R=B.parents[1];OLD=R/'work/z_score_20261014';UP=R/'work/z_uplifting_20261014'
sys.path.insert(0,str(UP/'code'))
from backend import np,torch,load_backend,predict,world_to_old

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2)
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def freeze():
 old=read(OLD/'protocols/public_pilot.json');receipt=read(OLD/'runs/public_receipt.json')
 p={'version':'z-miss-factorial-v1','created_at':now(),
 'purpose':'diagnose54 baseline FN and run two independent factors without tuning on resulting scores',
 'known_development_data':True,'no_claim_of_heldout_generalization':True,
 'factors':{'height':['previous abs(zbottom)<=.05m','remove ONLY absolute-height gate; unchanged valley and predicted in-table XY'],
           'camera':['previous supported10 only','previous10 unchanged plus image-motion-stabilized previously unsupported5']},
 'arms':['old_abs_gate','old_relative','motion_abs_gate','motion_relative'],
 'primary_factor_comparison':'old_relative vs old_abs_gate diagnoses absolute-height rejection on identical cached predictions',
 'secondary_coverage_comparison':'motion_abs_gate vs old_abs_gate extends camera coverage with identical event gates',
 'combined':'motion_relative vs motion_abs_gate measures removing height at same expanded camera coverage',
 'no_other_rule_change':{'window_radius_s':.16,'confidence':.75,'min_observations':5,'min_each_side':2,'nms_min_frames':10,
 'valley':'center-only local min, negative 2-observation before change and positive 2-observation after change',
 'coordinates':'unmodified official xy at the selected physical frame','table_xy_bounds_old_world':[0,1.525,0,2.74]},
 'camera_note':'SIFT similarity registration removes estimated global pan/zoom/rotation, not physical perspective-to-z ambiguity; training/input limitations remain',
 'unsupported_or_registration_failed':'unknown and no new predictions, full15 denominator retained; no baseline fallback in these z-only arms',
 'frozen_motion_protocol':{'path':str(B/'protocols/motion_protocol_v2.json'),'sha256':sha(B/'protocols/motion_protocol_v2.json')},
 'manual_inputs_note':'reference table points remain AI visual assistance; fixed reference fallback due occlusion before any new inference/score',
 'old_protocol':{'path':str(OLD/'protocols/public_pilot.json'),'sha256':sha(OLD/'protocols/public_pilot.json')},
 'old_receipt':{'path':str(OLD/'runs/public_receipt.json'),'sha256':sha(OLD/'runs/public_receipt.json')},
 'old_result_hashes':{x['video_id']:{'path':x['path'],'sha256':x['sha256']} for x in receipt['results']},
 'evaluation_files':old['evaluation_files'],
 'hashes':{str(x):sha(x) for x in [Path(__file__),UP/'code/backend.py',UP/'upstream/uplifting/model.py',UP/'weights/official_uplifting_ours.pt']},
 'no_parameter_sweep':True,'no_GT_parsed_by_generator':True,'torch_threads':4,'seed':20261014}
 dump(B/'protocols/experiment.json',p);print('experiment frozen',sha(B/'protocols/experiment.json'))

def verify():
 p=read(B/'protocols/experiment.json')
 for x in [p['old_protocol'],p['old_receipt'],p['frozen_motion_protocol'],*p['old_result_hashes'].values()]:assert sha(x['path'])==x['sha256']
 for f,h in p['hashes'].items():assert sha(f)==h
 return p

def select(cs,height):
 out=[];dec=[]
 for c in sorted(cs,key=lambda x:x['frame_id']):
  if height and not c['height_pass']:reason='height_gate'
  elif not c['table_xy_pass']:reason='xy_gate'
  elif out and c['frame_id']-out[-1]['frame_id']<10:reason='suppression10'
  else:out.append({k:c[k] for k in ['frame_id','x','y']});reason='emitted'
  dec.append({'frame_id':c['frame_id'],'reason':reason,'previous_emitted':out[-1]['frame_id'] if out else None})
 return {'events':out,'decisions':dec}

def save_predictions(name,byvideo):
 dest=B/'runs/predictions'/f'{name}.jsonl';dest.parent.mkdir(parents=True,exist_ok=True)
 with dest.open('x') as f:
  for vid,ev in byvideo.items():
   for e in ev:f.write(json.dumps({'video_id':vid,**e})+'\n')
 return {'path':str(dest),'sha256':sha(dest),'n':sum(len(es) for es in byvideo.values())}

def cached():
 p=verify();by={a:{} for a in ['old_abs_gate','old_relative']};aud=[]
 for vid,x in p['old_result_hashes'].items():
  r=read(x['path']);arms={a:select(r['candidates'],a=='old_abs_gate') for a in by}
  assert arms['old_abs_gate']['events']==r['arms']['uplifting_valley']['events']
  for a,s in arms.items():by[a][vid]=s['events']
  aud.append({'video_id':vid,'table_status':r['table_status'],'arms':arms})
 preds={a:save_predictions(a,v) for a,v in by.items()}
 dump(B/'runs/cached_results.json',{'protocol_sha256':sha(B/'protocols/experiment.json'),'videos':aud})
 dump(B/'runs/cached_receipt.json',{'status':'complete','created_at':now(),'predictions':preds,
  'protocol_sha256':sha(B/'protocols/experiment.json'),'results_sha256':sha(B/'runs/cached_results.json'),'GT_parsed':False})
 print(json.dumps({'cached_complete':True,'events':{a:q['n'] for a,q in preds.items()}}))

def motion():
 p=verify();source=read(p['old_protocol']['path']);mrp=B/'runs/motion_receipt.json';mr=read(mrp);assert mr['status']=='complete'
 reg={x['video_id']:x for x in mr['results']}
 seal={'created_at':now(),'motion_receipt_sha256':sha(mrp),'protocol_sha256':sha(B/'protocols/experiment.json')}
 dump(B/'protocols/model_motion_input_seal.json',seal)
 torch.set_num_threads(4);torch.manual_seed(20261014);start=time.perf_counter();model,info=load_backend();allpred={a:{} for a in ['motion_abs_gate','motion_relative']};receipts=[]
 for vid,x in p['old_result_hashes'].items():
  old=read(x['path']);m=source['sources'][vid]['meta'];trpath=source['sources'][vid]['inputs']['track'];assert sha(trpath['path'])==trpath['sha256'];tr=rows(trpath['path'])
  if old['table_status']=='supported':
   r={'video_id':vid,'source':'same_old_cached_prediction','candidates':old['candidates'],'windows':[], 'old_result_sha256':x['sha256']}
  elif vid not in reg:
   r={'video_id':vid,'source':'unknown_geometry','candidates':[],'windows':[]}
  else:
   rr=reg[vid];assert sha(rr['path'])==rr['sha256'];registration=read(rr['path']);tb=registration['table_input'];ts=np.array(registration['source_pts_s']);
   good={g['frame_id']:g for g in registration['frames'] if g['status']=='accepted'}
   fs=[i for i,t in enumerate(tr) if t['visible'] and t['confidence']>=.75 and i in good]
   warped={}
   for i in fs:
    H=np.array(good[i]['H_source_to_reference']);warped[i]=(H@np.array([tr[i]['x'],tr[i]['y'],1.]))[:2]
   r={'video_id':vid,'source':'new_motion_stabilized','registration_sha256':rr['sha256'],'reference_frame':tb['source_frame_id'],
       'source_pts_s':ts.tolist(),'accepted_registration_frames':len(good),'accepted_ball_frames':fs,
       'candidates':[],'windows':[],'table_input':tb}
   for i in [j for j,t in enumerate(tr) if t['visible'] and t['confidence']>=.75]:
    ff=[j for j in fs if abs(ts[j]-ts[i])<=.16+1e-9];w={'center':i,'frames':ff}
    if i not in good or i not in fs:w['status']='unknown_registration'
    elif len(ff)<5 or ff.index(i)<2 or len(ff)-ff.index(i)-1<2:w['status']='unknown_observation_support'
    else:
     xy=np.array([warped[j] for j in ff]);pos,spin=predict(model,xy,ts[ff],np.array(tb['table_xy_px']),resolution=(m['width'],m['height']),visibility=tb['visibility'])
     oldxyz=world_to_old(pos);z=oldxyz[:,2]-.02;k=ff.index(i)
     valley=bool(z[k]-z[k-2]<0<z[k+2]-z[k] and z[k]<=z[k-1] and z[k]<z[k+1])
     w.update(status='inferred',warped_input_xy=xy.tolist(),old_world_m=oldxyz.tolist(),z_bottom_m=z.tolist(),center_is_valley=valley)
     if valley:r['candidates'].append({'frame_id':i,'x':tr[i]['x'],'y':tr[i]['y'],'z_bottom_m':float(z[k]),'old_xyz_m':oldxyz[k].tolist(),
      'height_pass':bool(abs(z[k])<=.05),'table_xy_pass':bool(0<=oldxyz[k,0]<=1.525 and 0<=oldxyz[k,1]<=2.74),'evidence_frames':ff})
    r['windows'].append(w)
  r['arms']={a:select(r['candidates'],a=='motion_abs_gate') for a in allpred}
  for a,o in r['arms'].items():
   for e in o['events']:assert all(tr[e['frame_id']][k]==e[k] for k in ['x','y'])
   allpred[a][vid]=o['events']
  dest=B/'runs/extended'/f'{vid}.json';dump(dest,r);receipts.append({'video_id':vid,'path':str(dest),'sha256':sha(dest),
    'source':r['source'],'inferred_windows':sum(w['status']=='inferred' for w in r['windows']),
    'event_counts':{a:len(o['events']) for a,o in r['arms'].items()}})
  print(json.dumps(receipts[-1],ensure_ascii=False),flush=True)
 preds={a:save_predictions(a,v) for a,v in allpred.items()}
 dump(B/'runs/extended_receipt.json',{'status':'complete','created_at':now(),'protocol_sha256':sha(B/'protocols/experiment.json'),
   'input_seal_sha256':sha(B/'protocols/model_motion_input_seal.json'),'results':receipts,'predictions':preds,'elapsed_seconds':time.perf_counter()-start,
   'model_info':info,'GT_parsed':False,'timing_scope':'cached-track backend; excludes original ball detection and manual annotation'})
 print(json.dumps({'complete':True,'counts':{a:x['n'] for a,x in preds.items()},'elapsed_s':time.perf_counter()-start}),flush=True)

if __name__=='__main__':
 {'freeze':freeze,'cached':cached,'motion':motion}[sys.argv[1]]()
