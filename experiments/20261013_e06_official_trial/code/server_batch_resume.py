"""Persistent isolated two-arm official-runner batch; source env.sh before launch."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--run-id',required=True);a=ap.parse_args()
    if Path(a.run_id).name!=a.run_id or a.run_id in ('.','..'):raise ValueError('Invalid run id')
    exp=Path(__file__).resolve().parents[1];root=a.workspace.resolve()
    if not exp.is_relative_to(root/'experiments'):raise ValueError('Experiment outside workspace')
    run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    now=lambda:datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    status=dict(status='running',started_at=now(),pid=os.getpid(),exit_code=None,training_runs=0,
                full_inference_runs_completed=0,shared_default_changed=False)
    write=lambda:(run/'batch_status.json').write_text(json.dumps(status,indent=2)+'\n',encoding='utf8')
    write();(run/'pid.txt').write_text(str(os.getpid())+'\n',encoding='utf8')
    # The operator first reads project status, current PIDs/GPU usage and Git
    # state over SSH. Do not automatically kill another teammate's jobs.
    commands=[['nvidia-smi','-L'],
        [sys.executable,str(root/'participant/pingpang/integrity.py'),'--verify'],
        [sys.executable,str(root/'participant/basketball/integrity.py'),'--verify'],
        [sys.executable,str(root/'participant/pingpang/scripts/check_env.py')],
        [sys.executable,str(root/'participant/basketball/scripts/check_env.py')],
        [sys.executable,str(exp/'code/hydrate_server.py'),'--workspace',str(root),'--output',str(run/'hydration')],
        [sys.executable,str(exp/'code/run_isolated_cached.py'),'--version',str(exp/'versions/v001'),
         '--verify-only','--output',str(run/'private_path_check')]]
    try:
        with (run/'batch.log').open('w',encoding='utf8',buffering=1) as log:
            def execute(cmd):
                log.write(json.dumps(dict(started_at=now(),command=cmd))+'\n');log.flush()
                rc=subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,cwd=root/'participant').returncode
                if rc:raise RuntimeError(f'Exit {rc}: {cmd}')
            for cmd in commands:execute(cmd)
            for arm,module in [('B0','participant.solution:Solution'),('E06_v001','participant.e06_v001.solution:Solution')]:
                execute([sys.executable,str(exp/'code/run_isolated_cached.py'),'--version',str(exp/'versions/v001'),
                    '--input',str(root/'participant/pingpang/public_data'),'--output',str(run/arm),'--solution',module,
                    '--seed-cache',str(exp/'runs/full_v002/B0/trt_cache')])
                actual=json.loads((run/arm/'run_status.json').read_text(encoding='utf8'))
                manifest=json.loads((root/'participant/pingpang/public_data/manifest.json').read_text(encoding='utf8'))['videos']
                expected={m['video_id']:m['n_frames'] for m in manifest}
                completed={p['video_id']:p['frames'] for p in actual['videos'] if p['status']=='ok'}
                if (actual['status']!='ok' or actual['validation']['n_errors'] or completed!=expected
                        or len(actual['videos'])!=len(expected)):
                    raise RuntimeError(f'{arm} did not complete every input video with valid output')
                status['full_inference_runs_completed']+=1;write()
            status.update(status='ok',finished_at=now(),exit_code=0);write()
    except Exception as e:
        status.update(status='failed',finished_at=now(),exit_code=1,error=str(e));write();raise
    finally:
        (run/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='utf8')


if __name__=='__main__':main()
