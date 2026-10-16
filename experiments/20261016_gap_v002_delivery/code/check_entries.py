"""Check actual delivery imports, hierarchy, dependency and protected file identity."""
import ast
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from datetime import datetime

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1];V=EXP/'versions/v001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())

SCRIPT=r'''
import importlib,json,sys
from pathlib import Path
sys.dont_write_bytecode=True
taskroot=Path(sys.argv[1]);sys.path.insert(0,str(taskroot))
if len(sys.argv)>3 and sys.argv[3]:sys.path.append(sys.argv[3])
from run import load_solution
obj=load_solution('participant.solution:Solution')
assert not type(obj).__abstractmethods__
if taskroot.name=='pingpang':
 from participant.z_gap_v001.solution import Solution as Candidate
 from participant.official_reference import Solution as Original
 import participant.e06_v001.solution as e06
 import participant.e03_e06_v001.solution as e03
 assert type(obj) is Candidate
 assert e06.OfficialSolution is Original and e03.OfficialSolution is Original
 assert Original in Candidate.__mro__
 assert Candidate.__mro__[Candidate.__mro__.index(e06.Solution)+1] is Original
 from participant.z_auto_v001.models import dependencies
 dependencies()
 import segformer_plusplus.build_model
 import timm,einops
 assert callable(segformer_plusplus.build_model.create_model)
else:
 from participant.solution import Solution as Original
 assert type(obj) is Original
project=Path(sys.argv[2]).resolve()
escaped=[]
for mod in list(sys.modules.values()):
 f=getattr(mod,'__file__',None)
 if f and Path(f).is_absolute():
  path=Path(f).resolve()
  if project in path.parents and taskroot.resolve() not in path.parents:
   escaped.append(str(path))
assert not escaped, escaped
print(json.dumps(dict(task=taskroot.name,default_class=type(obj).__module__+'.'+type(obj).__name__,no_cycle=True,local_dependencies_ok=True,no_other_workspace_runtime_imports=True)))
'''

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='local_entries_v003');ap.add_argument('--local-dependencies',default='');args=ap.parse_args()
    run=EXP/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=datetime.now().astimezone().isoformat());dump(run/'run_status.json',state)
    try:
        checks=[]
        for task in ['pingpang','basketball']:
            result=subprocess.run([sys.executable,'-I','-c',SCRIPT,str(V/'participant'/task),str(ROOT),args.local_dependencies],capture_output=True,encoding='utf-8',timeout=60)
            (run/f'{task}_stdout.log').write_bytes(result.stdout.encode());(run/f'{task}_stderr.log').write_bytes(result.stderr.encode())
            assert result.returncode==0,(task,result.stderr)
            checks.append(json.loads(result.stdout.strip().splitlines()[-1]))
            result=subprocess.run([sys.executable,str(V/'participant'/task/'integrity.py'),'--verify'],capture_output=True,encoding='utf-8',timeout=20)
            (run/f'{task}_integrity.log').write_bytes((result.stdout+result.stderr).encode());assert result.returncode==0,result.stderr
        receipt=dict(status='ok',checks=checks,local_scipy_dependency_path=args.local_dependencies,model_forwards=0,training=0,server_connections=0,full_default_entry_GPU_acceptance='pending',
            source_hashes={p.relative_to(V).as_posix():sha(p) for p in V.rglob('*.py') if '__pycache__' not in p.parts})
        dump(EXP/'analysis/entry_checks.json',receipt);state.update(status='ok',exit_code=0)
        print(json.dumps(checks,indent=2))
    except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex));raise
    finally:state['finished_at']=datetime.now().astimezone().isoformat();dump(run/'run_status.json',state);(run/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
