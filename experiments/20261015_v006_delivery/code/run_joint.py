"""One real official joint run in a private mount namespace; no shared switch."""
import argparse,hashlib,json,os,shlex,subprocess,sys,time
from pathlib import Path
from datetime import datetime,timezone,timedelta
from verify_delivery import verify
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()

ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args();w=a.workspace;e=w/'experiments/20261015_v006_delivery';v=e/'versions/v001';r=e/'runs'/a.run_id;r.mkdir(parents=True,exist_ok=False)
state=dict(status='running',started_at=now(),pid=os.getpid(),training_runs=0,source_manifest_sha256=sha(v/'source_manifest.json'),execution_sources={p:sha(e/'code'/p) for p in ['run_joint.py','verify_delivery.py']});dump(r/'batch_status.json',state)
before=Path('/participant').resolve();default=sha(before/'pingpang/participant/solution.py');run_code=None
try:
 assert verify(w,v)['status']=='ok'
 for p,h in read(v/'source_manifest.json')['small_files'].items():assert sha(v/p)==h,p
 for x in read(v/'assets.json'):
  p=v/x['path'];assert p.is_file() and not p.is_symlink(),str(p)+' must survive private root mapping'
  assert sha(p)==x['sha256']
 for task in ['pingpang','basketball']:(r/'input'/task).mkdir(parents=True)
 (r/'output').mkdir()
 # No engine cache is linked; the official prepare/build time is recorded.
 candidate=v/'participant';expected=sha(candidate/'pingpang/participant/solution.py')
 shell='set -euo pipefail\nmount --make-rprivate /\n'
 for task in ['pingpang','basketball']:
  source=before/task/'public_data';dest=r/'input'/task
  shell+=shlex.join(['mount','--bind',str(source),str(dest)])+'\n'+shlex.join(['mount','-o','remount,bind,ro',str(dest)])+'\n'
 shell+=shlex.join(['mount','--bind',str(candidate),'/participant'])+'\nmount -o remount,bind,ro /participant\n'
 check="from pathlib import Path;import hashlib;assert hashlib.sha256(Path('/participant/pingpang/participant/solution.py').read_bytes()).hexdigest()=="+repr(expected)+";print('private candidate mapping verified',flush=True)"
 shell+=shlex.join([sys.executable,'-c',check])+'\nunset SOLUTION\nunset Z_AUTO_FINISH_WORKERS\n'
 shell+=shlex.join(['/participant/run_all.sh',str(r/'input'),str(r/'output')])+'\n'
 with (r/'official_joint_console.log').open('x') as out:
  proc=subprocess.Popen(['unshare','--mount','--propagation','private','/bin/bash','--noprofile','--norc','-c',shell],stdout=out,stderr=subprocess.STDOUT)
  state['private_namespace_pid']=proc.pid;dump(r/'batch_status.json',state);run_code=proc.wait()
 (r/'official_exit_code.txt').write_text(str(run_code)+'\n');assert run_code==0,'Official joint run failed'
 assert Path('/participant').resolve()==before and sha(before/'pingpang/participant/solution.py')==default,'Shared root changed'
 info={}
 for task,count,frames in [('pingpang',15,2109),('basketball',2,1500)]:
  s=read(r/'output'/task/'run_status.json');assert s['status']=='ok' and len(s['videos'])==count and s['totals']['frames']==frames and s['validation']['n_errors']==0
  info[task]=dict(timing=s['timing'],performance=s['performance'],solution_info=s.get('solution_info'),videos=count,frames=frames)
 # Exact original frozen v006 output, never choose by public GT.
 old=w/'experiments/20261015_z_auto_trial/runs/preserving_full_v001/New_A/predictions.jsonl';new=r/'output/pingpang/predictions.jsonl'
 assert new.read_bytes()==old.read_bytes(),'Default-entry predictions differ; inspect before adoption'
 total=sum(p.stat().st_size for p in (r/'output').rglob('*') if p.is_file());assert total<1024**3
 result=dict(status='ok',official_joint_exit_code=run_code,default_entries_used=True,pingpang_predictions_exact_to_v006=True,shared_participant_mapping_unchanged=True,cold_engine_caches=True,total_output_bytes=total,tasks=info,source_manifest_sha256=state['source_manifest_sha256'],hidden_generalization_proven=False)
 dump(r/'verified_joint.json',result);state.update(status='ok',exit_code=0,finished_at=now());print(json.dumps(result,indent=2))
except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),official_joint_exit_code=run_code,finished_at=now());raise
finally:
 state['shared_participant_mapping_unchanged']=Path('/participant').resolve()==before and sha(before/'pingpang/participant/solution.py')==default
 dump(r/'batch_status.json',state);(r/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
