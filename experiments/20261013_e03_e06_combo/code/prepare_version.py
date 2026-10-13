"""Freeze a private official snapshot and reused modules before evaluation."""
import argparse
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone,timedelta
import zipfile

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code-root',type=Path,required=True);a=ap.parse_args()
    v=EXP/'versions/v001';lock=v/'source_manifest.json'
    if lock.exists():raise ValueError('Version already frozen')
    archive=ROOT/'participant.zip'
    assert sha(archive)=='93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'
    receipt=[]
    with zipfile.ZipFile(archive) as z:
        for name in z.namelist():
            rel=Path(name)
            assert not rel.is_absolute() and '..' not in rel.parts and rel.parts[0]=='participant'
            if name.endswith('/') or rel.suffix.lower() in ('.mp4','.onnx','.engine','.pt','.pth'):continue
            target=v/rel;raw=z.read(name)
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():assert target.read_bytes()==raw
            else:target.write_bytes(raw)
            receipt.append(dict(path=name,sha256=hashlib.sha256(raw).hexdigest()))
    e03=a.code_root/'participant/pingpang/participant/e03_events.py'
    assert sha(e03)=='3e3cb14f51546db71239006a650b5de66d95537ec0817a3675f7957715727a6c'
    (v/'participant/pingpang/participant/e03_events.py').write_bytes(e03.read_bytes())
    old=ROOT/'experiments/20261013_e06_official_trial/versions/v001'
    old_lock=json.loads((old/'source_manifest.json').read_text(encoding='utf-8'))
    for rel,digest in old_lock['version_sources'].items():
        assert sha(old/rel)==digest,rel
        if rel.startswith('participant/pingpang/participant/e06_v001/'):
            target=v/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes((old/rel).read_bytes())
    r=ROOT/'experiments/20261011_e03_official_trial/configs/r_fixed12.json'
    assert sha(r)=='3e1193cb8e1afdc002251131c96ad42718300feba26c89d8e16d97f85fb656bb'
    (v/'participant/pingpang/participant/e03_e06_v001/r_config.json').write_bytes(r.read_bytes())
    dump(v/'official_sources.json',dict(archive_sha256=sha(archive),small_files=receipt,weights='external, not loaded or copied'))
    sources={p.relative_to(v).as_posix():sha(p) for p in sorted(v.rglob('*')) if p.is_file()}
    dump(lock,dict(frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
                  protocol_sha256=sha(EXP/'protocol.json'),sources=sources,
                  auxiliary={p.relative_to(EXP).as_posix():sha(p) for p in sorted((EXP/'code').glob('*.py'))}))
    print(f'Frozen {len(receipt)} original small files and {len(sources)} total source/config files')

if __name__=='__main__':main()
