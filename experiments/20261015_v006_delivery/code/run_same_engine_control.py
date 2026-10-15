"""Resolve historical cold-engine mismatch using the frozen v006 on one engine."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def projection(z):
 return dict(reference=[dict(frame_id=r['frame_id'],visibility=r['visibility'],usable=r['geometry']['usable'],reason=r['geometry']['reason']) for r in z['reference_review']],reference_frame=z['reference_frame'],parent=z['current_2d'],registration=[{k:r[k] for k in ['frame_id','status','reason','gates'] if k in r} for r in z['registration']],windows=[{k:r[k] for k in ['center','frames','status','center_is_valley'] if k in r} for r in z['windows']],candidates=[{k:r[k] for k in ['frame_id','x','y','height_pass','xy_pass']} for r in z['candidates']],events=z['events'],fused=z['fused'])

ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);a=ap.parse_args();w=a.workspace;e=w/'experiments/20261015_v006_delivery';joint=e/'runs/joint_default_v001';r=e/'runs/same_engine_control_v001';r.mkdir(exist_ok=False);state=dict(status='running',started_at=now(),pid=os.getpid());dump(r/'batch_status.json',state)
try:
 j=read(joint/'batch_status.json');assert j['official_joint_exit_code']==0 and j['shared_participant_mapping_unchanged']
 assert j['status']=='failed' and 'predictions differ' in j['error']
 for task in ['pingpang','basketball']:assert read(joint/'output'/task/'run_status.json')['status']=='ok'
 assert not subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],text=True).strip(),'GPU now occupied; do not start control'
 v=w/'experiments/20261015_z_auto_trial/versions/v006';lock=read(v/'source_manifest.json')
 for p,h in lock['sources'].items():assert sha(v/p)==h,p
 cache=joint/'output/pingpang/trt_cache';engines={str(p.relative_to(cache)):sha(p) for p in cache.rglob('*.engine')};assert len(engines)==1
 (r/'trt_cache').symlink_to(cache.resolve(),target_is_directory=True)
 env=os.environ.copy();env.pop('SOLUTION',None);env['Z_AUTO_FINISH_WORKERS']='16';env['PYTHONPATH']=str(v/'participant/pingpang')
 args=[sys.executable,str(v/'participant/pingpang/run.py'),'--input',str(w/'participant/pingpang/public_data'),'--output',str(r),'--solution','participant.z_auto_v001.solution:Solution','--decoder','gpu']
 state.update(args=args,engine_hashes=engines,frozen_manifest_sha256=sha(v/'source_manifest.json'),execution_source_sha256=sha(Path(__file__)));dump(r/'batch_status.json',state)
 with (r/'console.log').open('x') as out:code=subprocess.call(args,cwd=v/'participant/pingpang',env=env,stdout=out,stderr=subprocess.STDOUT)
 (r/'official_exit_code.txt').write_text(str(code)+'\n');assert code==0
 s=read(r/'run_status.json');assert s['status']=='ok' and s['totals']['frames']==2109 and s['validation']['n_errors']==0 and s['timing']['engine_build_sec']==0
 assert engines=={str(p.relative_to(cache)):sha(p) for p in cache.rglob('*.engine')}
 assert (r/'predictions.jsonl').read_bytes()==(joint/'output/pingpang/predictions.jsonl').read_bytes(),'Same-engine final predictions differ'
 rows=[]
 for p in sorted((r/'diagnostics').glob('*_events.json')):
  x=read(p);y=read(joint/'output/pingpang/diagnostics'/p.name);assert x['raw_detections']==y['raw_detections'];assert projection(x['automatic_z'])==projection(y['automatic_z']);rows.append(p.name)
 assert len(rows)==15
 result=dict(status='ok',official_joint_exit_code=0,original_joint_postcheck_status_preserved=j['status'],same_engine_predictions_byte_exact=True,all_15_raw_and_algorithm_decisions_exact=True,engine_hashes=engines,engine_build_sec=0,shared_default_unchanged=j['shared_participant_mapping_unchanged'],historical_cold_engine_difference_preserved=True,scope='Delivery adapter versus frozen v006 with the same newly built detector engine; not hidden-set evidence')
 dump(r/'verified_same_engine.json',result);state.update(status='ok',exit_code=0,finished_at=now());print(json.dumps(result,indent=2))
except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
finally:dump(r/'batch_status.json',state);(r/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
