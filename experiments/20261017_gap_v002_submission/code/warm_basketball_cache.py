"""Reuse a completed quick-check engine during full ping-pong inference, once only."""
import json,time,shutil,hashlib
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission')
def main():
    run=EXP/'runs/acceptance_v001';deadline=time.monotonic()+900
    while time.monotonic()<deadline:
        state=json.loads((run/'run_status.json').read_text())
        if 'basketball_solution' in state['completed']:break
        if state['status']!='running':raise RuntimeError('Acceptance stopped before completed quick check')
        time.sleep(1)
    else:raise TimeoutError('Finite warm-cache wait ended')
    src=Path('/participant/basketball/scripts/out_check_solution/trt_cache');dst=run/'joint/basketball/trt_cache'
    if dst.exists():raise FileExistsError('Do not modify an already initialized full-run cache')
    dst.parent.mkdir(parents=True,exist_ok=True);shutil.copytree(src,dst)
    files={}
    for p in src.rglob('*'):
        if p.is_file():
            h=hashlib.sha256(p.read_bytes()).hexdigest();assert hashlib.sha256((dst/p.relative_to(src)).read_bytes()).hexdigest()==h
            files[p.relative_to(src).as_posix()]=h
    assert any(n.endswith('.engine') for n in files)
    (EXP/'analysis/basketball_warm_cache.json').write_text(json.dumps(dict(source=str(src),destination=str(dst),files=files),indent=2)+'\n')
    print('Completed-engine cache copied and hashes verified',len(files),flush=True)
if __name__=='__main__':main()
