"""Small helpers for a strictly cal/dev-only experiment."""
import datetime
import hashlib
import json
import os
import pathlib
import sys

PREVIOUS = pathlib.Path(__file__).resolve().parents[2] / '20261016_basketball_identity_audit' / 'code'
sys.path.insert(0, str(PREVIOUS))
import standard_metrics as metrics

SPLITS = {
    'cal': ('basketball-train-calibration-tracking', 12, 9000),
    'dev': ('basketball-internal-dev', 9, 6750),
}


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def save(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=lambda x: x.item()) + '\n',
                 encoding='utf-8', newline='\n')


def sha(p):
    with p.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
        return digest.hexdigest()


def check_manifest(path, split):
    name, count, frames = SPLITS[split]
    manifest = read(path / 'manifest.json')
    assert manifest['name'] == name and len(manifest['videos']) == count
    assert sum(v['n_frames'] for v in manifest['videos']) == frames
    return manifest


def recorded_run(output, work):
    output.mkdir(parents=True, exist_ok=False)
    state = {'command': [sys.executable, *sys.argv], 'pid': os.getpid(),
             'started_at': now(), 'status': 'running'}
    save(output / 'process.json', state)
    try:
        work()
        state.update(status='completed', exit_code=0)
    except BaseException as error:
        state.update(status='failed', exit_code=1, error=repr(error))
        raise
    finally:
        save(output / 'process.json', dict(state, finished_at=now()))
