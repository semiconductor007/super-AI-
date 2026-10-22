"""Recover exactly 153 parent files plus three new files in a new directory."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/mnt/storage/experiments/20261020_three_tracks_integration_codex_v001/versions/v001/participant')
DEST = ROOT/'versions/v001/participant'
manifest = json.loads((ROOT/'runtime_manifest.json').read_text())
assert len(manifest['files']) == 156 and not DEST.exists()
for row in manifest['files'][:153]:
    p = SOURCE/row['path']
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row['sha256'], row['path']
for row in manifest['files']:
    p = SOURCE/row['path'] if row in manifest['files'][:153] else ROOT/'overlay'/Path(row['path']).name
    # Overlay has exactly the same module filename, no arbitrary path discovery.
    if row not in manifest['files'][:153]:
        p = ROOT/'overlay/e07_async_reference_v001'/Path(row['path']).name
    assert hashlib.sha256(p.read_bytes()).hexdigest() == row['sha256'], row['path']
    d = DEST/row['path']
    d.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p, d)
    if d.suffix == '.sh':
        d.chmod(0o755)
assert all(hashlib.sha256((DEST/r['path']).read_bytes()).hexdigest() == r['sha256'] for r in manifest['files'])
print(json.dumps(dict(status='deployed', parent_files=153, total_files=156)))
