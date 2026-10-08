"""Persistent worker with exclusive launch marker, log, PID and exit code."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

EXP = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--protocol', default='protocol.json')
    a = ap.parse_args()
    if not a.run.replace('_','').isalnum():
        raise ValueError('Invalid run identifier')
    logs = EXP / 'logs'
    logs.mkdir(exist_ok=True)
    marker = logs / (a.run + '.launch.json')
    if not a.worker:
        with marker.open('x') as f:
            json.dump(dict(run=a.run, launcher_pid=os.getpid()), f)
        with (logs / (a.run+'.log')).open('ab') as log:
            p = subprocess.Popen([sys.executable, __file__, '--run', a.run, '--protocol', a.protocol, '--worker'],
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        print('worker', p.pid, flush=True)
    else:
        data = json.loads(marker.read_text())
        data['worker_pid'] = os.getpid()
        p = subprocess.Popen([sys.executable, str(EXP/'code/pipeline.py'), '--run', a.run, '--protocol', a.protocol])
        data['pipeline_pid'] = p.pid
        marker.write_text(json.dumps(data))
        rc = p.wait()
        (logs/(a.run+'.rc')).write_text(str(rc)+'\n')
        raise SystemExit(rc)
