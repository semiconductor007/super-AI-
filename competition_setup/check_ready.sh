#!/usr/bin/env bash
set -euo pipefail
source /mnt/storage/competition_setup/env.sh
cd /participant
for task in pingpang basketball; do
  python "$task/integrity.py" --verify
  python "$task/scripts/check_env.py"
done
python - <<'CHECKPY'
import torch
n=torch.cuda.device_count()
assert n==2, f"Expected two allocated GPUs, got {n}"
for i in range(n):
    with torch.cuda.device(i):
        x=torch.arange(16,device=f'cuda:{i}',dtype=torch.float32).reshape(4,4)
        y=x @ torch.eye(4,device=f'cuda:{i}')
        torch.cuda.synchronize(i)
        assert torch.equal(x,y)
        print(f'GPU {i} compute PASS: {torch.cuda.get_device_name(i)}')
CHECKPY
