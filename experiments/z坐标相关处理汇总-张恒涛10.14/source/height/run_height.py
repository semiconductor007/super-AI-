"""One-factor cached height-margin ablation. Never parses event annotations."""
from pathlib import Path
import sys, json, hashlib, math, time
from datetime import datetime
from zoneinfo import ZoneInfo
sys.dont_write_bytecode=True
B=Path(__file__).resolve().parents[1];ROOT=B.parents[1]
ARMS={'baseline':0.,'soft_025':.25,'soft_050':.5,'soft_100':1.}

def read(p):return json.loads(Path(p).read_text())
def rows(p):return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def ref(p):return {'path':str(Path(p).resolve()),'sha256':sha(p)}
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def dump(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('x') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False)
def frozen(r):assert sha(r['path'])==r['sha256'],r['path'];return read(r['path'])

def freeze():
 source=ROOT/'work/z_context_20261014/protocols/context.json';ctx=read(source)
 p={'created_at':now(),'version':'height-relative-margin-v1','primary_arm':'soft_050','arms':ARMS,
    'purpose':'Replace only absolute predicted-height rejection for the same already-existing valley candidates; adaptive height margin, not calibrated soft probability.',
    'feature':'P=min(z[k-2],z[k-1],z[k+1],z[k+2])-z[k] from the SAME original supported window; no cross-window z series.',
    'score':'S=0.05+lambda*P-abs(z[k]); accept height iff S>=0',
    'feature_interpretation':'Conservative local contrast proxy, NOT calibrated contact probability, true prominence, or physical height uncertainty.',
    'height_band_m':.05,'score_threshold':0.,'same_window_center_only':True,
    'unchanged':{'candidate_generation':True,'valley_rule':'z[k]<=z[k-1] and z[k]<z[k+1] and z[k]<z[k-2] and z[k]<z[k+2]',
      'XY_bounds':[0,1.525,0,2.74],'confidence':.75,'time_radius_s':.16,'minimum_points':5,'minimum_each_side':2,
      'NMS':'chronological minimum10 physical frames; first accepted event wins; no protected-baseline supplement',
      'coordinates':'same original unwarped official ball point for ALL four arms; prior endpoint refinement is not combined',
      'camera_registration':'reuse cached accepted transforms; no new registration','table_inputs':'reuse prior manual geometry; v000094 remains unsupported'},
    'guardrail':'Primary soft_050 must improve full15 /75 AND precision >= baseline59/66. Sensitivity arms are descriptive, never chosen as a winner from this run. Record all original TP losses and newly created FP.',
    'known_development_data':True,'prior_eight_height_misses_known_before_design':True,'independent_validation':False,
    'no_new_parameters_or_arms_after_results':True,'no_new_model_inference':True,'no_training':True,'GT_parsed_by_generator':False,
    'source_protocol':ref(source),'inputs':ctx['inputs'],'evaluation_files':ctx['evaluation_files'],
    'baseline_predictions':ref(ROOT/'work/z_endpoint_20261014/runs/predictions/baseline_center.jsonl'),
    'previous_no_height_predictions':ref(ROOT/'work/z_miss_20261014/runs/predictions/motion_relative.jsonl'),
    'previous_no_height_scores':ref(ROOT/'work/z_miss_20261014/analysis/complete_scores.json'),
    'code':ref(__file__),'unknown_policy':'Never create a valley or infer height when original window support is absent.',
    'risks':['Weaker-neighbor contrast can miss true events with an almost-flat immediate rebound.',
      'False ball points, racket hits or net events can also form deep predicted valleys.',
      'Newly admitted early candidates can suppress original true events even though all original candidates still pass the height gate.',
      'lambda1 can be permissive for negative z; negative z is not measured below-table penetration.',
      'Absolute height, local contrast and XY share model errors and are not independent evidence.',
      'Contrast is not normalized for unequal actual observation time gaps; timestamps are recorded without changing the original windows.',
      'No new confidence score, table padding, detector, event classifier or coordinate refinement is added.']}
 dump(B/'protocols/height.json',p);print('frozen',sha(B/'protocols/height.json'),flush=True)

def feature(z,k):
 assert k>=2 and len(z)-k-1>=2 and all(math.isfinite(float(v)) for v in z)
 c=float(z[k]); nn=[float(z[i]) for i in [k-2,k-1,k+1,k+2]]
 assert c<=nn[1] and c<nn[0] and c<nn[2] and c<nn[3]
 p=min(nn)-c;assert p>=0
 return {'center_z_m':c,'neighbor_z_m':nn,'contrast_m':p}

def select(candidates,weight):
 out=[];decisions=[]
 for c in sorted(candidates,key=lambda c:c['frame_id']):
  score=.05+weight*c['contrast_m']-abs(c['center_z_m']);hp=score>=0
  assert not c['original_height_pass'] or hp
  previous=out[-1]['frame_id'] if out else None
  if not hp:reason='height_gate'
  elif not c['table_xy_pass']:reason='xy_gate'
  elif previous is not None and c['frame_id']-previous<10:reason='suppression10'
  else:reason='emitted';out.append({k:c[k] for k in ['frame_id','x','y']})
  decisions.append({'frame_id':c['frame_id'],'score_margin_m':score,'height_pass':hp,'reason':reason,'previous_emitted':previous})
 return {'events':out,'decisions':decisions}

def run():
 pp=B/'protocols/height.json';p=read(pp);assert sha(__file__)==p['code']['sha256'];assert p['arms']==ARMS
 frozen(p['source_protocol']);assert sha(p['baseline_predictions']['path'])==p['baseline_predictions']['sha256']
 source_refs={};results=[];preds={a:[] for a in ARMS};t0=time.perf_counter()
 for vid,item in p['inputs'].items():
  ext=frozen(item['extended']);old=frozen(item['old_window'])
  for r in [item['extended'],item['old_window']]:source_refs[r['path']]=r
  sr=item['official_source']['inputs']
  for key in ['track','receipt']:
   assert sha(sr[key]['path'])==sr[key]['sha256'];source_refs[sr[key]['path']]=sr[key]
  rr=read(sr['receipt']['path'])
  assert rr['model_sha256']=='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
  assert rr['original_detector_sha256']=='212c050ba2701fc33085eacb532be9a5eb286736a3dc454d0c3b1d391d62bd3b'
  assert rr['no_blurball_inputs']
  track={t['frame_id']:t for t in rows(sr['track']['path'])}
  r=old if ext['source']=='same_old_cached_prediction' else ext
  windows={w['center']:w for w in r['windows']};ts=r.get('source_pts_s',[])
  cs=[]
  for c in ext['candidates']:
   f=c['frame_id'];w=windows[f];assert w['status']=='inferred' and w['center_is_valley']
   assert w['frames']==c['evidence_frames'];k=w['frames'].index(f)
   ft=feature(w['z_bottom_m'],k);assert ft['center_z_m']==c['z_bottom_m']
   assert bool(abs(ft['center_z_m'])<=.05)==c['height_pass']
   xyz=c['old_xyz_m'];assert bool(0<=xyz[0]<=1.525 and 0<=xyz[1]<=2.74)==c['table_xy_pass']
   assert track[f]['visible'] and track[f]['confidence']>=.75
   assert all(c[j]==track[f][j] for j in ['x','y'])
   nn=[w['frames'][i] for i in [k-2,k-1,k+1,k+2]]
   cs.append({'frame_id':f,'x':c['x'],'y':c['y'],**ft,'original_height_pass':c['height_pass'],
      'table_xy_pass':c['table_xy_pass'],'old_xyz_m':xyz,'confidence':track[f]['confidence'],
      'neighbor_frames':nn,'neighbor_dt_s':[ts[j]-ts[f] for j in nn],
      'original_window_frames':w['frames'],'source_window_center':f})
  if ext['source']=='unknown_geometry':assert not cs
  arms={a:select(cs,weight) for a,weight in ARMS.items()}
  assert arms['baseline']['events']==ext['arms']['motion_abs_gate']['events'],vid
  for a,s in arms.items():preds[a].extend({'video_id':vid,**e} for e in s['events'])
  q=B/'runs/videos'/f'{vid}.json';dump(q,{'video_id':vid,'source':ext['source'],'meta':item['official_source']['meta'],'candidates':cs,'arms':arms})
  results.append({'video_id':vid,**ref(q),'candidates':len(cs),'events':{a:len(s['events']) for a,s in arms.items()}})
  print(vid,'candidates',len(cs),'events',results[-1]['events'],flush=True)
 assert preds['baseline']==rows(p['baseline_predictions']['path'])
 pf={}
 for a,events in preds.items():
  q=B/'runs/predictions'/f'{a}.jsonl';q.parent.mkdir(parents=True,exist_ok=True)
  with q.open('x') as f:
   for e in events:f.write(json.dumps(e)+'\n')
  pf[a]={**ref(q),'n':len(events)}
 for path,r in source_refs.items():assert sha(path)==r['sha256']
 dump(B/'runs/receipt.json',{'status':'complete','created_at':now(),'protocol_sha256':sha(pp),'code_sha256':sha(__file__),
    'results':results,'prediction_files':pf,'verified_sources':list(source_refs.values()),'GT_parsed':False,
    'elapsed_seconds':time.perf_counter()-t0,'timing_scope':'cached candidate selection only; not full pipeline speed'})
 print('complete',flush=True)

if __name__=='__main__':{'freeze':freeze,'run':run}[sys.argv[1]]()
