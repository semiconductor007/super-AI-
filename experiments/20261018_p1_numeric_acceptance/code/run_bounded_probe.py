"""Persistent single bounded diagnostic job; preflight failure prevents inference."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,required=True)
    args=p.parse_args()
    exp=args.experiment.resolve()
    status_path=exp/'analysis/job_status_v001.json'
    if status_path.exists():raise FileExistsError(status_path)
    state=dict(status='running',started_at_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),commands=[])
    def save():status_path.write_text(json.dumps(state,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save()
    commands=[('official_preflight',[sys.executable,str(exp/'code/server_preflight.py'),'--experiment',str(exp)]),
              ('six_table_forwards',[sys.executable,str(exp/'code/probe_table_repeat.py'),
                '--pingpang-root','/mnt/storage/experiments/20261018_runtime_opt_contact_pair/versions/runtime_v001/participant/pingpang',
                '--input-root','/mnt/storage/participant/pingpang/public_data',
                '--protocol',str(exp/'protocol.json'),'--output',str(exp/'runs/table_repeat_v001/result.json'),
                '--device','cuda:1'])]
    rc=1
    try:
        for name,cmd in commands:
            state['active_stage']=name
            row=dict(stage=name,command=cmd,started_at_utc=datetime.now(timezone.utc).isoformat())
            state['commands'].append(row)
            save()
            with (exp/'logs'/(name+'.console.log')).open('x') as log:
                q=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd='/mnt/storage')
            row.update(exit_code=q.returncode,finished_at_utc=datetime.now(timezone.utc).isoformat())
            save()
            if q.returncode:raise RuntimeError(f'{name} exited {q.returncode}')
        state['status']='completed'
        rc=0
    except BaseException:
        state['status']='failed'
        state['error']=traceback.format_exc()
    finally:
        state['exit_code']=rc
        state['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        save()
        (exp/'logs/job_v001.exit_code').write_text(str(rc)+'\n')
    return rc


if __name__=='__main__':sys.exit(main())
