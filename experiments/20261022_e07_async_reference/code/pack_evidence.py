"""Seal this public-only batch's small evidence after completion."""
import hashlib
import io
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
assert (ROOT/'batch.exit').read_text().strip() == '0'
for name in ('full_v001', 'full_v002_reverse'):
    assert json.loads((ROOT/'runs'/name/'comparison_status.json').read_text())['status'] == 'complete'
files = []
for folder in (ROOT/'runs', ROOT/'analysis'):
    for p in sorted(folder.rglob('*')):
        if p.is_file() and 'trt_cache' not in p.parts and p.suffix in ('.json', '.jsonl', '.log'):
            assert not p.is_symlink() and p.stat().st_size < 64*1024*1024
            files.append(p)
files += [ROOT/n for n in ('runtime_manifest.json', 'public_input_manifest.json', 'batch.exit', 'batch.log', 'batch.pid')]
manifest = {'files': []}
archive = ROOT/'received/full_evidence_v001.tar.gz'
with archive.open('xb') as handle:
    with tarfile.open(fileobj=handle, mode='w:gz') as tar:
        for p in files:
            data = p.read_bytes()
            name = p.relative_to(ROOT).as_posix()
            manifest['files'].append(dict(path=name,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
            info = tarfile.TarInfo(name)
            info.size, info.mode, info.mtime = len(data), 0o644, 0
            tar.addfile(info,io.BytesIO(data))
        data = (json.dumps(manifest,indent=2)+'\n').encode()
        info = tarfile.TarInfo('evidence_manifest.json')
        info.size = len(data)
        tar.addfile(info,io.BytesIO(data))
receipt = dict(files=len(files),bytes=archive.stat().st_size,sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
(ROOT/'received/archive_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt))
