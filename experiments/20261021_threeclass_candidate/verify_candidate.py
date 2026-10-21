"""Read-only verification; no model imports, training, network or GPU."""
from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
runtime = root / 'participant'
manifest = root / 'runtime_manifest.json'
if not runtime.exists():
    runtime = root / 'versions/v001/participant'
    manifest = root / 'received/runtime_manifest.json'
rows = json.loads(manifest.read_text(encoding='utf-8'))['files']
for row in rows:
    path = runtime / row['path']
    data = path.read_bytes()
    assert len(data) == row['bytes'], row['path']
    assert hashlib.sha256(data).hexdigest() == row['sha256'], row['path']
print(json.dumps({'status': 'passed', 'runtime_files': len(rows), 'gpu_runs': 0}))
