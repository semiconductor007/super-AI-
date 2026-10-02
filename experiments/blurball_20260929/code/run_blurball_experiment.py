"""Run unchanged official framework, validate and score; sample GPU usage."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path('/mnt/storage/experiments/blurball_20260929')
FRAMEWORK = Path('/participant/pingpang')
PYTHON = '/opt/conda/envs/conda_env/bin/python'


def run(mode, output_root):
    out = output_root / ('run_' + mode)
    out.mkdir(parents=True, exist_ok=False)
    done = threading.Event()
    def sample():
        with (out / 'gpu_samples.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['unix_time', 'index', 'memory_used_mib', 'utilization_percent'])
            while not done.is_set():
                result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                         '--format=csv,noheader,nounits'], capture_output=True, text=True)
                for row in csv.reader(result.stdout.splitlines()):
                    writer.writerow([time.time(), *[x.strip() for x in row]])
                handle.flush()
                done.wait(0.5)
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    env = os.environ.copy()
    env['BLURBALL_BOUNCE_MODE'] = mode
    start = time.time()
    try:
        with (out / 'console.log').open('w') as log:
            result = subprocess.run([PYTHON, 'run.py', '--input', str(FRAMEWORK/'public_data'),
                                     '--output', str(out), '--decoder', 'gpu',
                                     '--solution', 'participant.blurball_solution:Solution'],
                                    cwd=FRAMEWORK, env=env, stdout=log, stderr=subprocess.STDOUT)
    finally:
        done.set()
        monitor.join(timeout=10)
    (out / 'process.json').write_text(json.dumps({'exit_code': result.returncode,
         'process_wall_sec': time.time()-start, 'mode': mode}, indent=2))
    print('RUN_FINISHED', mode, result.returncode, flush=True)
    if result.returncode:
        print((out/'console.log').read_text()[-12000:], flush=True)
        raise RuntimeError('Official framework failed')
    with (out/'validation.log').open('w') as log:
        result = subprocess.run([PYTHON, 'validate.py', '--manifest', str(FRAMEWORK/'public_data/manifest.json'),
                                 '--predictions', str(out/'predictions.jsonl')], cwd=FRAMEWORK,
                                 stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        print('VALIDATOR_FAILED', (out/'validation.log').read_text(), flush=True)
        raise RuntimeError('Official prediction validator failed')
    subprocess.run([PYTHON, str(ROOT/'code/scoring/score.py'),
                    '--manifest', str(FRAMEWORK/'public_data/manifest.json'),
                    '--gt', str(FRAMEWORK/'public_data/gt_public.jsonl'),
                    '--predictions', str(out/'predictions.jsonl'),
                    '--run-status', str(out/'run_status.json'),
                    '--output', str(out/'score.json')], check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-root', type=Path, default=ROOT / time.strftime('rerun_%Y%m%d_%H%M%S'))
    args = parser.parse_args()
    for mode in ('robust', 'official'):
        run(mode, args.output_root)
