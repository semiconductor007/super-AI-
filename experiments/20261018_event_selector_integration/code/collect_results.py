"""Seal completed full inference evidence, omitting model/engine/video assets."""
import hashlib
import json
import subprocess
import tarfile
from pathlib import Path
from datetime import datetime, timezone, timedelta

EXP=Path(__file__).resolve().parents[1]


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode())


def main():
    out=EXP/'runs/full_v001'
    state=json.loads((out/'run_status.json').read_text())
    assert state['status'] in ('ok','failed') and not state['active_pid']
    dest=EXP/'delivery';dest.mkdir(exist_ok=True)
    archive=dest/'full_v001_results.tar.gz'
    if archive.exists():raise FileExistsError(archive)
    post={}
    for name,args in [('gpu',['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader']),
                      ('processes',['ps','-eo','pid,ppid,comm,etimes'])]:
        r=subprocess.run(args,capture_output=True,text=True);post[name]=dict(exit_code=r.returncode,stdout=r.stdout,stderr=r.stderr)
    dump(EXP/'analysis/full_postflight.json',post)
    files=[p for p in out.rglob('*') if p.is_file() and not p.is_symlink() and 'trt_cache' not in p.parts]
    files.extend([EXP/'analysis/full_postflight.json',EXP/'logs/full_v001.log',EXP/'logs/full_v001.pid.json',
                  EXP/'analysis/source_bundle_receipt_v002.json',Path(__file__)])
    identities={p.relative_to(EXP).as_posix():dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(files)}
    manifest=EXP/'analysis/full_evidence_manifest.json'
    dump(manifest,dict(files=identities,archive_includes_manifest=True,source_state=state))
    with tarfile.open(archive,'w:gz') as tar:
        for p in files+[manifest]:tar.add(p,arcname=p.relative_to(EXP).as_posix(),recursive=False)
    receipt=dict(bytes=archive.stat().st_size,sha256=sha(archive),files=len(files)+1,
         created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),run_status=state['status'])
    dump(EXP/'analysis/full_evidence_receipt.json',receipt)
    print(json.dumps(receipt))


if __name__=='__main__':main()
