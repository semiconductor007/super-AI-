"""Exclusive persistent worker, PID marker, log, and exit code."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--worker', action='store_true')
    a = ap.parse_args()
    if not a.run.replace('_', '').isalnum():
        raise ValueError('Invalid run ID')
    logs = EXP / 'logs'
    logs.mkdir(exist_ok=True)
    marker = logs / (a.run + '.launch.json')
    if not a.worker:
        with marker.open('x') as f:
            json.dump(dict(run=a.run, launcher_pid=os.getpid()), f)
        with (logs / (a.run + '.log')).open('ab') as log:
            p = subprocess.Popen([sys.executable, __file__, '--run', a.run, '--worker'],
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print('worker', p.pid, flush=True)
    else:
        data = json.loads(marker.read_text())
        data['worker_pid'] = os.getpid()
        marker.write_text(json.dumps(data))
        p = subprocess.Popen([sys.executable, str(EXP / 'code/resume_candidate.py'), '--run', a.run])
        data['pipeline_pid'] = p.pid
        marker.write_text(json.dumps(data))
        rc = p.wait()
        (logs / (a.run + '.rc')).write_text(str(rc) + '\n')
        raise SystemExit(rc)
