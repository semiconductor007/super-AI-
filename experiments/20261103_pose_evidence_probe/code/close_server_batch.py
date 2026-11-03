"""Verify finished batch, preserve shared changes, record completion, close SSH."""
import getpass
import hashlib
import json
from pathlib import Path
import shlex
import sys
from datetime import datetime, timezone
sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
import paramiko

EXP = Path(__file__).resolve().parents[1]
LOCAL = EXP / 'runs/server_pose_v001'
BASE = '/mnt/storage/experiments/20261103_pose_evidence_probe/server_batches/pose_v001'


def digest(b):
    return hashlib.sha256(b).hexdigest()


def main():
    collected = json.loads((LOCAL / 'collection_receipt.json').read_text())
    adapter = json.loads((LOCAL / 'server_adapter_receipt.json').read_text())
    note = ('2026-11-03 pose evidence batch finished: all 921 unique native candidates from development121, inner/outer exit0; '
            'no training/event filtering/baseline switch/protected33. Inputs, payload and downloaded evidence verified. '
            'GPU stage complete; local visual/reliability analysis pending. '
            'Current baseline official+P1/AUTO2. Details: experiments/20261103_pose_evidence_probe/实验记录.md\n\n').encode('utf-8')
    password = getpass.getpass('SSH password (not logged): ')
    c = paramiko.SSHClient()
    c.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
    c.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        c.connect('183.222.230.12', port=58340, username='root', password=password,
                  look_for_keys=False, allow_agent=False, timeout=25, auth_timeout=25)
        password = None
        with c.open_sftp() as s:
            assets = []
            for row in adapter['files']:
                with s.open(BASE + '/' + row['path'], 'rb') as f:
                    b = f.read()
                assert digest(b) == row['sha256']
                assets.append(dict(path=row['path'], sha256=digest(b)))
            with s.open('/mnt/storage/STATUS.md', 'rb') as f:
                previous = f.read()
            (LOCAL / 'server_status_before_closeout.md').write_bytes(previous)
            data = (EXP / '实验记录.md').read_bytes()
            path = '/mnt/storage/experiments/20261103_pose_evidence_probe/实验记录.md'
            try:
                s.stat(path)
            except FileNotFoundError:
                with s.open(path, 'wx') as f:
                    f.write(data)
            else:
                with s.open(path, 'rb') as f:
                    assert f.read() == data, 'Existing experiment record differs; preserve it'
            with s.open(path, 'rb') as f:
                assert digest(f.read()) == digest(data)
        code = '''from pathlib import Path
import hashlib,json,subprocess
b=Path(BASE);s=json.loads((b/'runs/probe_v001/run_status.json').read_text())
assert s['state']=='completed' and s['passed'] and s['claimed_model_calls']==s['completed_model_calls']==921
assert (b/'runs/probe_v001.preflight/exit_code.txt').read_text().strip()=='0'
assert (b/'runs/probe_v001/exit_code.txt').read_text().strip()=='0'
assert hashlib.sha256((b/'evidence.zip').read_bytes()).hexdigest()==EVIDENCE_SHA
p=Path('/mnt/storage/STATUS.md');old=p.read_bytes();assert hashlib.sha256(old).hexdigest()==STATUS_SHA
assert NOTE not in old;p.write_bytes(NOTE+old)
g=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True);assert g.returncode==0
print(json.dumps(dict(state=s['state'],calls=s['completed_model_calls'],gpu_compute=g.stdout,server_status_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),shared_AGENTS_deletion_preserved=not Path('/mnt/storage/AGENTS.md').exists())))
'''.replace('Path(BASE)', 'Path(' + repr(BASE) + ')').replace('EVIDENCE_SHA', repr(collected['evidence_sha256'])).replace('STATUS_SHA', repr(digest(previous))).replace('NOTE', repr(note))
        _, out, err = c.exec_command('bash -lc ' + shlex.quote("source /mnt/storage/competition_setup/env.sh\npython - <<'PY'\n" + code + '\nPY\n'), timeout=90)
        stdout, stderr = out.read().decode(), err.read().decode()
        rc = out.channel.recv_exit_status()
        result = dict(checked_utc=datetime.now(timezone.utc).isoformat(), exit_code=rc,
                      stdout=stdout, stderr=stderr, adapter_assets=assets,
                      experiment_record_sha256=digest(data), previous_server_status_sha256=digest(previous))
        with (LOCAL / 'server_closeout_receipt.json').open('x', encoding='utf-8', newline='\n') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write('\n')
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if rc:
            raise RuntimeError('Server closeout failed; retain evidence and inspect receipt')
    finally:
        password = None
        c.close()


if __name__ == '__main__':
    main()
