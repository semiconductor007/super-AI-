"""Persistent bounded GPU capture; call after the user's power-on message."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from datetime import datetime,timezone,timedelta
from pathlib import Path

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--run-id',required=True);a=ap.parse_args()
    root=a.workspace.resolve();exp=Path(__file__).resolve().parents[1]
    if not exp.is_relative_to(root/'experiments'):ap.error('controller must be inside the target workspace')
    if Path(a.run_id).name!=a.run_id or a.run_id in ('','.','..'):ap.error('invalid run ID')
    run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_at=now(),pid=os.getpid(),exit_code=None,
                task='four-video heatmap capture only',training_runs=0,full_inference_runs=0)
    write(run/'batch_status.json',status);(run/'pid.txt').write_text(str(os.getpid())+'\n')
    try:
        with (run/'run.log').open('w',encoding='utf-8',buffering=1) as log:
            def execute(command):
                log.write(json.dumps(dict(started_at=now(),command=command))+'\n');log.flush()
                result=subprocess.run(command,cwd=root,stdout=log,stderr=subprocess.STDOUT)
                if result.returncode:raise RuntimeError(f'Exit {result.returncode}: {command}')
            lock=read(exp/'code_lock.json')
            for rel,h in lock['files'].items():
                if sha(exp/rel)!=h:raise RuntimeError('capture code changed: '+rel)
            protocol=read(exp/'protocol.json');parent=root/'experiments'/protocol['parent_experiment']
            task=parent/'versions/v001/participant/pingpang'
            # Full official admission before loading any GPU model.
            execute(['nvidia-smi','-L'])
            for t in ('pingpang','basketball'):
                execute([sys.executable,str(root/f'participant/{t}/integrity.py'),'--verify'])
                execute([sys.executable,str(root/f'participant/{t}/scripts/check_env.py')])
            execute([sys.executable,str(task/'integrity.py'),'--verify'])
            command=[sys.executable,str(exp/'code/capture_heatmaps.py'),
                     '--project-root',str(task),'--input-root',str(root/'participant/pingpang/public_data'),
                     '--manifest',str(root/'participant/pingpang/public_data/manifest.json'),
                     '--onnx',str(task/'participant/weights/ball.onnx'),
                     '--output',str(run/'capture'),
                     '--seed-cache',str(root/'experiments/20261013_e06_official_trial/runs/full_v002/B0/trt_cache')]
            execute(command)
            receipt=read(run/'capture/capture_receipt.json')
            if receipt['status']!='ok' or sum(v['frames_read'] for v in receipt['summaries'])!=702:
                raise RuntimeError('capture receipt incomplete')
            # Preserve float32 bytes; compress for transfer, exclude TRT cache.
            archive=run/'capture_evidence.tar.gz'
            with tarfile.open(archive,'w:gz') as tar:
                for p in (run/'capture').rglob('*'):
                    if p.is_file() and 'trt_cache' not in p.relative_to(run/'capture').parts:
                        tar.add(p,arcname=p.relative_to(run/'capture').as_posix())
            status.update(status='ok',exit_code=0,captured_frames=702,
                          evidence_sha256=sha(archive),evidence_bytes=archive.stat().st_size,
                          capture_receipt_sha256=sha(run/'capture/capture_receipt.json'))
    except BaseException as error:
        status.update(status='failed',exit_code=1,error=f'{type(error).__name__}: {error}')
        raise
    finally:
        status['finished_at']=now();write(run/'batch_status.json',status)
        (run/'exit_code.txt').write_text(str(status['exit_code'])+'\n')

if __name__=='__main__':main()
