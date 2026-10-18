"""Verify the received snapshot without imports, bytecode writes or model execution."""
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo


def verify():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'analysis/runtime_manifest.json').read_text(encoding='utf-8'))
    snapshot = root / 'versions/v001'
    actual = {p.relative_to(snapshot).as_posix() for p in snapshot.rglob('*') if p.is_file()}
    assert actual == set(manifest['files']), 'Missing or extra runtime files'
    for name, sha in manifest['files'].items():
        payload = (snapshot / name).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == sha, name
        if name.endswith('.py'):
            compile(payload, name, 'exec')
    protected = 0
    for task in ['pingpang', 'basketball']:
        taskroot = snapshot / 'participant' / task
        integrity = json.loads((taskroot / '.integrity.json').read_text(encoding='utf-8'))
        # Use the official manifest hashes; normalize platform path spelling only.
        files = integrity['protected']
        for name, rec in files.items():
            if not isinstance(rec, (str, dict)):
                raise ValueError('Unknown integrity schema')
            expected = rec.get('sha256') if isinstance(rec, dict) else rec
            payload = (taskroot / name.replace('\\', '/')).read_bytes()
            assert hashlib.sha256(payload).hexdigest() == expected, (task, name)
            protected += 1
    return dict(status='passed', checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                runtime_files=len(actual), official_manifest_hashes_checked=protected,
                python_syntax_passed=True, new_inference=0,
                scope='Local file/integrity-manifest and syntax validation only; not official GPU environment or runtime self-test')


if __name__ == '__main__':
    print(json.dumps(verify(), ensure_ascii=False))
