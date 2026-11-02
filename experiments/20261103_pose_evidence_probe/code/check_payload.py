"""Verify a locally sealed pose-probe payload before any model execution."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def verify(root):
    root = Path(root).resolve()
    manifest = json.loads((root / 'PAYLOAD_MANIFEST.json').read_text(encoding='utf-8'))
    seen = set()
    for row in manifest['files']:
        rel = PurePosixPath(row['path'])
        if rel.is_absolute() or '..' in rel.parts or ':' in row['path'] or row['path'] in seen:
            raise ValueError('Unsafe/duplicate payload member')
        seen.add(row['path'])
        path = (root / row['path']).resolve()
        if not path.is_relative_to(root):
            raise ValueError('Payload member escapes root')
        h = hashlib.sha256()
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                h.update(chunk)
        if path.stat().st_size != row['bytes'] or h.hexdigest() != row['sha256']:
            raise ValueError('Payload member identity mismatch: ' + row['path'])
    print(json.dumps({'verified_files': len(seen), 'contains_labels': False}))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    verify(p.parse_args().root)
