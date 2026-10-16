"""Verify this self-contained delivery with Python's standard library."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

root=Path(__file__).resolve().parent
manifest=json.loads((root/'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
for name,identity in manifest['files'].items():
    p=root/name
    if not p.is_file():raise SystemExit('MISSING: '+name)
    if p.stat().st_size!=identity['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=identity['sha256']:
        raise SystemExit('HASH MISMATCH: '+name)
for task in ['pingpang','basketball']:
    result=subprocess.run([sys.executable,str(root/'participant'/task/'integrity.py'),'--verify'])
    if result.returncode:raise SystemExit(result.returncode)
print('PACKAGE HASHES AND OFFICIAL INTEGRITY PASSED:',len(manifest['files']),'files')
print('This does not run models or confirm GPU environment or platform submission.')
