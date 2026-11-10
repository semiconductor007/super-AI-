"""Retrieve the three sealed basketball assets; no remote writes or inference."""
import getpass
import hashlib
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

EXP = Path(__file__).resolve().parents[1]
SNAPSHOT = EXP / 'runs/source_bfcc79f/extracted'
RECEIPT = SNAPSHOT / 'experiments/20261108_basketball_tracklet_refine/analysis/delivery_v2/verification.json'
DEST = EXP / 'runs/basketball_assets_v001'
REMOTE = '/mnt/storage/basketball_linyh_holdout_20261016'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    rows = json.loads(RECEIPT.read_text(encoding='utf-8'))['manifest']['files']
    selected = [r for r in rows if '/weights/' in r['path'] or r['path'].startswith('licenses/')]
    assert len(selected) == 3
    DEST.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass('SSH password (memory only): ')
    result = dict(started_utc=datetime.now(timezone.utc).isoformat(), remote_root=REMOTE,
                  read_only_server=True, inference_runs=0, training_runs=0, assets=[])
    try:
        client.connect('183.222.230.12', port=58340, username='root', password=password,
                       look_for_keys=False, allow_agent=False, timeout=25, auth_timeout=25)
        password = None
        with client.open_sftp() as sftp:
            sftp.get_channel().settimeout(120)
            for name in ('AGENTS.md', 'STATUS.md'):
                try:
                    with sftp.open('/mnt/storage/' + name, 'rb') as stream:
                        data = stream.read() if name == 'AGENTS.md' else b''.join(stream.readline() for _ in range(8))
                    (DEST / name).write_bytes(data)
                except FileNotFoundError:
                    result[name] = 'absent; follow current user-provided workspace instructions'
            for row in selected:
                name = row['path']
                assert not Path(name).is_absolute() and '..' not in Path(name).parts
                target = DEST / name
                if target.is_file():
                    data = target.read_bytes()
                    assert len(data) == row['bytes'] and digest(data) == row['sha256'], name
                    result['assets'].append(dict(row, state='verified', reused_local=True))
                    continue
                try:
                    with sftp.open(REMOTE + '/' + name, 'rb') as stream:
                        stream.prefetch(row['bytes'], max_concurrent_requests=32)
                        data = stream.read()
                except FileNotFoundError:
                    result['assets'].append(dict(row, state='missing_remote'))
                    continue
                assert len(data) == row['bytes'] and digest(data) == row['sha256'], name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                result['assets'].append(dict(row, state='verified'))
                print(json.dumps(dict(path=name, bytes=len(data), sha256=digest(data))), flush=True)
        result['complete'] = all(r['state'] == 'verified' for r in result['assets'])
    finally:
        password = None
        client.close()
        result['ended_utc'] = datetime.now(timezone.utc).isoformat()
        (DEST / 'receipt.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(dict(complete=result['complete'], assets=result['assets'])), flush=True)


if __name__ == '__main__':
    main()
