"""Verify server archive SHA, safe paths and every payload, without overwriting."""
import hashlib
import json
from pathlib import Path
import tarfile

EXP=Path(__file__).resolve().parents[1]
received=EXP/'received'
archive=received/'server_evidence.tar.gz'
receipt=json.loads((received/'server_archive_receipt.json').read_text(encoding='utf8'))
digest=hashlib.sha256(archive.read_bytes()).hexdigest()
assert digest==receipt['archive_sha256']
assert archive.stat().st_size==receipt['archive_bytes']
with tarfile.open(archive,'r:gz') as tar:
    members=tar.getmembers()
    assert len(members)==receipt['files']
    for m in members:
        target=(EXP/m.name).resolve()
        assert target.is_relative_to(EXP.resolve()) and m.isfile(),m.name
        data=tar.extractfile(m).read()
        if target.exists():assert target.read_bytes()==data,('Existing evidence differs',m.name)
        else:
            target.parent.mkdir(parents=True,exist_ok=True)
            target.write_bytes(data)
manifest=json.loads((EXP/'server_evidence_manifest.json').read_text(encoding='utf8'))['files']
for r in manifest:
    p=EXP/r['path']
    assert p.stat().st_size==r['bytes'],r['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256'],r['path']
report=dict(status='passed',archive_sha256=digest,archive_files=len(members),
            payload_files_verified=len(manifest),overwritten_files=0)
(EXP/'analysis/evidence_verification.json').write_bytes((json.dumps(report,indent=2)+'\n').encode('utf8'))
print(json.dumps(report))
