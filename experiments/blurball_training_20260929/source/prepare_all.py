"""Run deterministic independent video-cache shards and retain logs."""
import json
from pathlib import Path
import subprocess
import sys
import time

root = Path('/mnt/storage/experiments/blurball_training_20260929')
start = time.time()
jobs = []
for index in range(4):
    log = (root/'logs'/f'cache_shard_{index}.log').open('w')
    argv = [sys.executable, '-u', str(root/'code/training/prepare.py'),
            '--dataset-root', '/mnt/storage/datasets/pp_train_data',
            '--cache-dir', str(root/'cache'), '--num-shards', '4',
            '--shard-index', str(index), '--opencv-threads', '2']
    jobs.append((subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT), log))
codes = []
for process, log in jobs:
    codes.append(process.wait())
    log.close()
result = {'exit_codes': codes, 'elapsed_seconds': time.time()-start,
          'cached_videos': len(list((root/'cache/clips').glob('*/metadata.json')))}
(root/'cache_prepare_result.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
sys.exit(int(any(codes)))
