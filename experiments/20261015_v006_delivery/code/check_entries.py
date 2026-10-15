"""Fresh-process official entry loading and delivery resource selection, no GPU."""
import argparse,hashlib,json,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone,timedelta

ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--local-dependencies',type=Path);ap.add_argument('--version',type=Path);a=ap.parse_args();e=a.workspace/'experiments/20261015_v006_delivery';v=a.version or e/'versions/v001';r=e/'runs'/a.run_id;r.mkdir(parents=True,exist_ok=False)
def dump(p,x):p.write_bytes((json.dumps(x,indent=2)+'\n').encode())
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
state=dict(status='running',started_at=now());dump(r/'run_status.json',state)
try:
 script='''
import importlib,json,sys,os
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,sys.argv[1])
if sys.argv[3]:sys.path.insert(0,sys.argv[3])
from run import load_solution
default=load_solution('participant.solution:Solution')
explicit=load_solution('participant.delivery_v006.solution:Solution')
assert type(default) is type(explicit)
assert not type(default).__abstractmethods__
task=sys.argv[2]
if task=='basketball':
 from participant.solution import Solution as Official
 assert type(default) is Official
 print(json.dumps(dict(task=task,default_and_explicit_same=True,official_reference_preserved=True)))
else:
 from core.types import RunContext
 import participant.delivery_v006.solution as entry
 from participant.z_auto_v001.solution import Solution as Frozen
 import participant.official_reference as reference
 import participant.e06_v001.solution as prior
 assert prior.OfficialSolution is reference.Solution
 for name in ['reset','process_frame','finish_video']:assert getattr(type(default),name) is getattr(Frozen,name)
 checks=[]
 for capacity,request,expected in [(16,None,16),(8,None,8),(16,'8',8),(16,'16',16),(8,'16',8)]:
  env={} if request is None else {'Z_AUTO_FINISH_WORKERS':request}
  def original_prepare(self,context):
   self.finish_workers=int(os.environ.get('Z_AUTO_FINISH_WORKERS','8'))
   context.info['original_prepare_ran']=True
  context=RunContext('/input','/output','gpu')
  with patch.dict(os.environ,env,clear=True),patch.object(entry,'inspect',lambda:dict(recommended_finish_workers=capacity,quota_verified=capacity==16)),patch.object(Frozen,'prepare',original_prepare) as fn:
   default.prepare(context)
  assert default.finish_workers==expected and context.info['z_auto_finish_workers']==expected and context.info['original_prepare_ran']
  checks.append(dict(available=capacity,requested=request,selected=expected))
 with patch.dict(os.environ,{'Z_AUTO_FINISH_WORKERS':'9'},clear=True):
  try:default.prepare(RunContext('/input','/output','gpu'))
  except ValueError:pass
  else:raise AssertionError('Unknown delivery resource setting accepted')
 project=Path(sys.argv[4]).resolve();task_root=Path(sys.argv[1]).resolve()
 for module in tuple(sys.modules.values()):
  location=getattr(module,'__file__',None)
  if location and Path(location).is_absolute():
   file=Path(location).resolve()
   if project in file.parents:assert task_root in file.parents,str(file)+' escaped delivery runtime tree'
 print(json.dumps(dict(task=task,default_and_explicit_same=True,no_import_cycle=True,frozen_inference_methods_exact=True,resource_selection=checks,invalid_setting_rejected=True,no_other_workspace_runtime_imports=True)))
'''
 rows=[]
 for task in ['pingpang','basketball']:
  result=subprocess.run([sys.executable,'-I','-c',script,str(v/'participant'/task),task,str(a.local_dependencies) if a.local_dependencies else '',str(a.workspace)],capture_output=True,text=True,encoding='utf-8',timeout=30)
  (r/(task+'_stdout.log')).write_bytes(result.stdout.encode());(r/(task+'_stderr.log')).write_bytes(result.stderr.encode());assert result.returncode==0,(task,result.stderr)
  rows.append(json.loads(result.stdout.strip().splitlines()[-1]))
 result=dict(status='ok',scope='Import and prepare configuration only; actual models not loaded by mocked prepare',local_extra_dependencies=str(a.local_dependencies) if a.local_dependencies else None,GPU_runs=0,model_forwards=0,checks=rows,runtime_sources={p.relative_to(v).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in v.rglob('*.py') if '__pycache__' not in p.parts})
 dump(r/'result.json',result);dump(e/'analysis'/f'{a.run_id}.json',result);state.update(status='ok',exit_code=0,finished_at=now());print(json.dumps(rows,indent=2))
except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
finally:dump(r/'run_status.json',state);(r/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())
