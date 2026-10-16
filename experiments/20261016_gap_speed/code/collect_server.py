"""Seal completed/failed run evidence without copying models or engine caches."""
import argparse
import hashlib
import json
import subprocess
import tarfile
from datetime import datetime,timezone,timedelta
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--run-id',required=True);a=ap.parse_args()
    e=a.workspace/'experiments/20261016_gap_speed';r=e/'runs'/a.run_id
    state=json.loads((r/'batch_status.json').read_text());assert state['status']!='running'
    receipt=r/'evidence_identity.json';assert not receipt.exists()
    files=[p for root in [r,e/'logs'] for p in root.rglob('*')
           if p.is_file() and not p.is_symlink() and 'trt_cache' not in p.parts and p.suffix!='.engine']
    manifests={}
    for version in ['baseline','v001','v002']:
        v=e/'versions'/version;p=v/'source_manifest.json';lock=json.loads(p.read_text())
        for rel,h in lock['sources'].items():assert sha(v/rel)==h,rel
        manifests[version]=dict(manifest_sha256=sha(p),sources_verified=len(lock['sources']))
    stamp=datetime.now(timezone(timedelta(hours=8))).isoformat()
    identity=dict(collected_at=stamp,batch_status=state,manifests=manifests,
        actual_execution_helpers={p.name:sha(p) for p in (e/'code').glob('*.py')},
        files={p.relative_to(e).as_posix():sha(p) for p in sorted(files)})
    receipt.write_text(json.dumps(identity,ensure_ascii=False,indent=2)+'\n');files.append(receipt)
    target=e/'delivery'/(a.run_id+'_results.tar.gz');target.parent.mkdir(exist_ok=True);assert not target.exists()
    with tarfile.open(target,'x:gz') as tar:
        for p in sorted(files):tar.add(p,arcname=p.relative_to(e).as_posix(),recursive=False)
    for p in files:assert p.is_file()
    print(json.dumps(dict(path=str(target),bytes=target.stat().st_size,sha256=sha(target),files=len(files))))

if __name__=='__main__':main()
