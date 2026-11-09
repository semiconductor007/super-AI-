"""Restore one missing frozen rule copy, preserving the failed deploy receipt."""
import getpass
import hashlib
import json
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
import paramiko

local = ROOT / 'experiments/20261108_main_release_readiness/runs/packet_v001/bundle'
manifest = json.loads((local / 'PAYLOAD_MANIFEST.json').read_text(encoding='utf-8'))
row = next(r for r in manifest['files'] if r['path'] == 'rules/AGENTS.md')
data = (local / row['path']).read_bytes()
assert len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256']
base = '/mnt/storage/experiments/20261108_main_release_readiness/server_batches/release_v001/bundle'
pair = '/mnt/storage/experiments/20261108_engine_runtime_pair/server_batches/pair_v001'
c = paramiko.SSHClient()
c.load_system_host_keys()
try:
    c.connect('183.222.230.12', port=58340, username='root',
              password=getpass.getpass('SSH password: '), allow_agent=False,
              look_for_keys=False, timeout=25)
    s = c.open_sftp()
    target = base + '/' + row['path']
    try:
        s.stat(target)
    except FileNotFoundError:
        with s.open(target, 'wx') as f:
            f.write(data)
    else:
        assert hashlib.sha256(s.open(target).read()).hexdigest() == row['sha256']
    assert hashlib.sha256(s.open(target).read()).hexdigest() == row['sha256']
    # This server's SFTP rename is unavailable; preserve the receipt by copying.
    failed = s.open(pair + '/deploy_verify.json').read()
    with s.open(pair + '/deploy_verify_missing_rule.json', 'wx') as f:
        f.write(failed)
    script = "source /mnt/storage/competition_setup/env.sh\ncd " + shlex.quote(pair) + "\npython -B - <<'PY'\n"
    script += '''from pathlib import Path
import json,subprocess
p=subprocess.run(['python','-B','code/server_pair.py','--bundle-root','.',
                  '--output','../deploy_plan_rule_restored'],cwd='bundle',capture_output=True,text=True)
Path('deploy_verify.json').write_text(json.dumps(dict(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)))
print(p.stdout,p.stderr)
raise SystemExit(p.returncode)
PY
'''
    _, out, err = c.exec_command('bash -lc ' + shlex.quote(script), timeout=180)
    stdout, stderr = out.read().decode(), err.read().decode()
    rc = out.channel.recv_exit_status()
    receipt = dict(restored_path=target, sha256=row['sha256'], bytes=len(data),
                   verify_exit_code=rc, stdout=stdout, stderr=stderr,
                   preserved_failure='deploy_plan_only/batch_receipt.json')
    (EXP / 'runs/server_release_acceptance_v001/rule_restore_receipt.json').write_text(
        json.dumps(receipt, indent=2), encoding='utf-8')
    print(json.dumps(receipt))
    if rc:
        print(s.open(pair + '/deploy_plan_rule_restored/batch_receipt.json').read().decode())
    raise SystemExit(rc)
finally:
    c.close()
