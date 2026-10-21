"""Durable local stage logs, timestamps and exit codes; no silent stage retries."""
from datetime import datetime, timedelta, timezone
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--run-name',default='local_v001')
parser.add_argument('--stages',nargs='+',choices=['contract','public','training'],default=['contract','public','training'])
options=parser.parse_args()
if Path(options.run_name).name!=options.run_name:raise ValueError('Simple run name required')
RUN=EXP/'runs'/options.run_name
if RUN.exists(): raise FileExistsError('Use a new run or explicitly resume existing evidence; never overwrite it')
RUN.mkdir(parents=True)
clock=lambda:datetime.now(timezone(timedelta(hours=8))).isoformat()
save=lambda p,v:p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
status=dict(status='running',executor='Codex local static-revisit task',started_at=clock(),
            protocol_sha256=hashlib.sha256((EXP/'protocol.json').read_bytes()).hexdigest(),
            gpu_forwards=0,training_runs=0,complete_inference_runs=0,stages=[])
save(RUN/'run_status.json',status)
jobs=[('contract',[str(EXP/'code/check_contract.py')]),
      ('public',[str(EXP/'code/replay_local.py'),'public','--run',str(RUN)]),
      ('training',[str(EXP/'code/replay_local.py'),'training','--run',str(RUN)])]
for name,args in jobs:
    if name not in options.stages:continue
    command=[sys.executable,'-B','-X','utf8']+args
    step=dict(stage=name,command=command,started_at=clock())
    result=subprocess.run(command,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    (RUN/f'{name}.log').write_bytes(result.stdout)
    step.update(exit_code=result.returncode,finished_at=clock(),log=f'{name}.log')
    status['stages'].append(step)
    if name=='contract' and result.returncode==0:
        save(RUN/'contract_summary.json',json.loads(result.stdout))
    if result.returncode:
        status.update(status='failed',finished_at=clock())
        save(RUN/'run_status.json',status)
        print(result.stdout.decode('utf8',errors='replace'))
        raise SystemExit(result.returncode)
    save(RUN/'run_status.json',status)
    print(name+': exit 0',flush=True)
status.update(status='completed',finished_at=clock())
save(RUN/'run_status.json',status)
print('Results:',RUN)
