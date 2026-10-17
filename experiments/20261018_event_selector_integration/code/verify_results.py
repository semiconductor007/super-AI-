"""Verify archive and each member before adding completed server evidence locally."""
import hashlib
import json
import tarfile
from pathlib import Path, PurePosixPath

EXP=Path(__file__).resolve().parents[1]


def main():
    receipt=json.loads((EXP/'analysis/full_evidence_receipt.json').read_text(encoding='utf8'))
    archive=EXP/'delivery/full_v001_results.tar.gz'
    assert archive.stat().st_size==receipt['bytes']
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['sha256']
    payload={}
    with tarfile.open(archive,'r:gz') as tar:
        members=tar.getmembers();assert len(members)==receipt['files']
        for m in members:
            name=PurePosixPath(m.name)
            assert m.isfile() and not name.is_absolute() and '..' not in name.parts and '\\' not in m.name
            assert m.name not in payload
            payload[m.name]=tar.extractfile(m).read()
    manifest='analysis/full_evidence_manifest.json'
    expected=json.loads(payload[manifest])['files']
    assert set(payload)==set(expected)|{manifest}
    for name,row in expected.items():
        b=payload[name];assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256'],name
    for name,b in payload.items():
        p=EXP/name
        if p.exists():assert p.read_bytes()==b,name
        else:
            p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as f:f.write(b)
    state=json.loads((EXP/'runs/full_v001/run_status.json').read_text(encoding='utf8'))
    assert state['status']=='ok' and state['exit_code']==0
    print(json.dumps(dict(archive_sha256=receipt['sha256'],files_verified=len(expected),status=state['status'])))


if __name__=='__main__':main()
