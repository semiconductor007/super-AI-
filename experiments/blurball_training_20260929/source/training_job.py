"""Durable single training job with resource logging and explicit completion."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path('/mnt/storage/experiments/blurball_training_20260929')
OLD = Path('/mnt/storage/experiments/blurball_20260929')


def main():
    output = ROOT/'train_run'
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT/'code') + ':' + str(OLD/'code')
    env['OMP_NUM_THREADS'] = '4'
    env['MKL_NUM_THREADS'] = '4'
    command = [sys.executable, '-u', '-m', 'training.train',
               '--cache-dir', str(ROOT/'cache'),
               '--weights', str(OLD/'artifacts/blurball_best'),
               '--run-dir', str(output), '--runtime-package', 'blurball_runtime',
               '--epochs', '8', '--batch-size', '8', '--learning-rate', '0.00002',
               '--seed', '20260929', '--validation-groups', '03,08,11,15,23',
               '--validation-threshold', '0.7', '--patience', '3', '--workers', '4']
    if len(sys.argv) == 3 and sys.argv[1] == '--resume':
        command += ['--resume', sys.argv[2]]
    elif len(sys.argv) != 1:
        raise ValueError('Usage: training_job.py [--resume STATE_PATH]')
    invocation = {'argv': command, 'started_unix_time': time.time(),
                  'cwd': str(ROOT/'code'), 'gpu_device': 'cuda:0',
                  'source_hashes': {str(p.relative_to(ROOT/'code')):hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (ROOT/'code/training').glob('*.py')}}
    stamp = time.strftime('%Y%m%d_%H%M%S')
    (ROOT/'logs'/f'training_invocation_{stamp}.json').write_text(json.dumps(invocation,indent=2))
    done = threading.Event()
    def sample():
        with (ROOT/'logs'/f'training_gpu_{stamp}.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['unix_time', 'index', 'memory_used_mib', 'utilization_percent'])
            while not done.is_set():
                try:
                    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
                    if result.returncode:
                        raise RuntimeError(result.stderr.strip())
                    for row in csv.reader(result.stdout.splitlines()):
                        writer.writerow([time.time(), *[part.strip() for part in row]])
                    handle.flush()
                except Exception as exc:
                    with (ROOT/'logs'/'gpu_monitor_errors.log').open('a') as errors:
                        errors.write(f'{time.time()} {type(exc).__name__}: {exc}\n')
                done.wait(2)
    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    start = time.time()
    try:
        with (ROOT/'logs'/f'training_{stamp}.log').open('w') as log:
            process = subprocess.Popen(command, cwd=ROOT/'code', env=env,
                                       stdout=log, stderr=subprocess.STDOUT)
            (ROOT/'training_pid.json').write_text(json.dumps({'pid':process.pid, 'supervisor_pid':os.getpid(),
                        'log':str(ROOT/'logs'/f'training_{stamp}.log')},indent=2))
            code = process.wait()
    finally:
        done.set()
        monitor.join(timeout=8)
    result = {'exit_code':code, 'status':'complete' if code == 0 else 'failed',
              'process_wall_seconds':time.time()-start, 'invocation':invocation,
              'finished_unix_time':time.time()}
    (ROOT/'training_process_result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result), flush=True)
    sys.exit(code)


if __name__ == '__main__':
    main()
