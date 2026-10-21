"""Package the byte-identical teammate runtime and its original evidence."""
from pathlib import Path
import hashlib
import json
import zipfile

exp = Path(__file__).resolve().parents[1]
runtime = exp / 'versions/v001/participant'
rows = json.loads((exp/'received/runtime_manifest.json').read_text(encoding='utf-8'))['files']

def sha(data):
    return hashlib.sha256(data).hexdigest()

def pack(name, pairs):
    target = exp/'delivery'/name
    if target.exists():
        raise FileExistsError(target)
    expected = {}
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for path, arc in pairs:
            data = path.read_bytes()
            info = zipfile.ZipInfo(arc, (2026, 10, 21, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (0o100755 if arc.endswith('.sh') else 0o100644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
            expected[arc] = sha(data)
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(expected)
        for arc, digest in expected.items():
            assert sha(z.read(arc)) == digest
    digest = sha(target.read_bytes())
    target.with_suffix('.zip.sha256').write_text(digest+'  '+name+'\n', encoding='utf-8')
    return dict(archive=name, bytes=target.stat().st_size, sha256=digest, members=len(expected))

for row in rows:
    data = (runtime/row['path']).read_bytes()
    assert len(data)==row['bytes'] and sha(data)==row['sha256'], row['path']
pairs = [(runtime/r['path'], 'participant/'+r['path']) for r in rows]
pairs += [(exp/'README.md', 'README.md'), (exp/'verify_candidate.py', 'verify_candidate.py'),
          (exp/'received/runtime_manifest.json', 'runtime_manifest.json')]
results = [pack('threeclass_candidate_20261021.zip', pairs)]
received = exp/'received'
results.append(pack('teammate_evidence_20261020.zip', [(p, 'received/'+p.relative_to(received).as_posix())
    for p in sorted(received.rglob('*')) if p.is_file()]))
(exp/'analysis/package_receipt.json').write_text(json.dumps(dict(status='passed', runtime_files=len(rows),
    archives=results, upstream_code_changed=False, new_gpu_runs=0), ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
print(json.dumps(results))
