"""Replay saved z decisions and verify source coordinates, without model calls."""
import json,hashlib,math,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
E=Path(__file__).resolve().parents[1];W=Path(sys.argv[1]);R=E/'runs'/sys.argv[2]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
result=read(R/'result.json');assert result['protocol_sha256']==sha(E/'protocol.json')
life={x['video_id']:x for x in read(W/'experiments/20261014_candidate_scope_cleanup/analysis/lifecycle_check.json')['videos']}
control=[json.loads(s) for s in (R/'current_2d/predictions.jsonl').read_text().splitlines() if s.strip()]
count=0;emitted=0;registration=0;old_unchanged=True
for receipt in result['videos']:
 p=Path(receipt['path']);assert sha(p)==receipt['sha256'];r=read(p);vid=r['video_id'];d=read(W/'experiments/20261014_combo_conflict_selection/runs/full_v001/Release_v001/diagnostics'/f'{vid}_events.json');obs={x['observed_frame_id']:x['detection'] for x in d['raw_detections'] if not x['center_is_padding']};expected=[]
 original_control=sorted(d['combo_final_original']+life[vid]['additions'],key=lambda x:x['frame_id']);actual_control=[{k:p[k] for k in ['frame_id','x','y']} for p in control if p['video_id']==vid];assert original_control==actual_control
 for c in r['candidates']:
  f=c['frame_id'];q=obs[f];assert q and q['conf']>=.75 and c['x']==q['x'] and c['y']==q['y'];assert c['height_pass']==(abs(c['z_bottom_m'])<=.05);xyz=c['old_xyz_m'];assert c['xy_pass']==(0<=xyz[0]<=1.525 and 0<=xyz[1]<=2.74)
  if c['height_pass'] and c['xy_pass'] and (not expected or f-expected[-1]['frame_id']>=10):expected.append({k:c[k] for k in ['frame_id','x','y']})
 assert expected==r['events'];emitted+=len(expected)
 candidate_frames={c['frame_id'] for c in r['candidates']};replayed=set()
 good={x['frame_id'] for x in r['registration'] if x['status']=='accepted'};registration+=len(good)
 for w in r['windows']:
  if w['status']!='inferred':continue
  f=w['center'];ff=w['frames'];assert f in good and f in ff and len(ff)>=5;k=ff.index(f);assert k>=2 and len(ff)-k-1>=2
  assert all(g in good and obs.get(g) is not None and obs[g]['conf']>=.75 for g in ff)
  z=w['z_bottom_m'];assert len(z)==len(ff);valley=z[k]-z[k-2]<0<z[k+2]-z[k] and z[k]<=z[k-1] and z[k]<z[k+1];assert bool(valley)==w['center_is_valley']
  if valley:replayed.add(f)
  count+=1
 assert replayed==candidate_frames
 if not r['table_supported']:assert not r['events'] and not r['windows'] and not r['registration']
for arm in ['auto_z','auto_z_then_2d_gap10']:
 rows=[json.loads(x) for x in (R/arm/'predictions.jsonl').read_text().splitlines() if x.strip()]
 assert all(isinstance(p['frame_id'],int) and all(math.isfinite(p[k]) and p[k]>=0 for k in ['x','y']) for p in rows)
 for v in result['videos']:
  original=read(Path(v['path']))['events'];final=[{k:p[k] for k in ['frame_id','x','y']} for p in rows if p['video_id']==v['video_id']]
  assert all(p in final for p in original)
  if arm.endswith('gap10'):
   additions=[p for p in final if p not in original]
   for p in additions:assert all(abs(p['frame_id']-q['frame_id'])>=10 for q in final if p is not q)
resume=read(E/'analysis/cached_v002_resume_receipt.json')
for name,digest in resume['records'].items():assert sha(E/'runs/cached_v002/videos'/name)==digest
verification=dict(checked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),videos=len(result['videos']),saved_unique_z_windows=count,auto_z_events=emitted,accepted_registration_frames=registration,valley_gate_spacing_and_coordinates_replayed=True,all_original_z_events_preserved_in_fusion=True,previous_two_videos_unchanged=True,new_model_calls=0,full_inference_FPS=None)
(E/'analysis/verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8');print(json.dumps(verification))
