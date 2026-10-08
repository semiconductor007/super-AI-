"""Hash and archive completed raw runs, excluding cached engines and symlinks."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
from pathlib import Path
import tarfile

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):
            h.update(b)
    return h.hexdigest()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--archive',type=Path,required=True)
    a=ap.parse_args()
    receipt=EXP/'analysis/result_receipt_full_v2.json'
    if a.archive.exists() or receipt.exists():
        raise ValueError('Refuse overwrite archive/receipt')
    if not (EXP/'logs/full_v2.rc').exists():
        raise ValueError('Worker has not exited')
    files=[]
    for directory in [EXP/'runs/full_v1', EXP/'runs/full_v2', EXP/'logs']:
        files.extend(p for p in directory.rglob('*') if p.is_file() and not p.is_symlink() and 'trt_cache' not in p.parts)
    files.extend(p for p in (EXP/'analysis').glob('weight_*') if p.is_file())
    paths=sorted(set(files))
    info={p.relative_to(ROOT).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in paths}
    with tarfile.open(a.archive,'w:gz') as t:
        for p in paths:
            t.add(p,arcname=p.relative_to(ROOT).as_posix())
    doc=dict(collected_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),files=info,
             archive=dict(path=str(a.archive),sha256=sha(a.archive),bytes=a.archive.stat().st_size),
             collector_sha256=sha(Path(__file__)),engine_cache_excluded=True,
             worker_exit_code=int((EXP/'logs/full_v2.rc').read_text()),
             run_status=json.loads((EXP/'runs/full_v2/run_status.json').read_text()))
    receipt.write_text(json.dumps(doc,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(files=len(info),archive=doc['archive'],worker_exit_code=doc['worker_exit_code'])))
