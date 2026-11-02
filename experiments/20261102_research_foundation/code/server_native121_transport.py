"""Transport for the user-authorized fixed native121 batch; password in env only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import sys
import time

sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
import paramiko

EXP = Path(__file__).resolve().parents[1]
LOCAL = EXP / 'runs/server_native121_v001'
BASE = '/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001'
PAYLOAD_SHA = '02ddf0f04bc049f0e77502791da5c6300c52b8afa9a75485f8c4eb4e565ab585'


def save(name, value):
    LOCAL.mkdir(parents=True, exist_ok=True)
    (LOCAL / name).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def remote(client, script, name):
    stdin, stdout, stderr = client.exec_command('bash -lc ' + shlex.quote(script), timeout=900)
    out, err = stdout.read().decode('utf-8', 'replace'), stderr.read().decode('utf-8', 'replace')
    code = stdout.channel.recv_exit_status()
    save(name, {'exit_code': code, 'stdout': out, 'stderr': err})
    if code:
        raise RuntimeError(f'Remote operation failed: {name}, exit {code}: {err[-1500:]}')
    return out


def preflight(client):
    sftp = client.open_sftp()
    documents = {}
    for name in ('AGENTS.md', 'STATUS.md'):
        try:
            with sftp.open('/mnt/storage/' + name, 'rb') as f:
                data = f.read()
            (LOCAL / ('server_before_' + name)).write_bytes(data)
            documents[name] = {'exists': True, 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
        except FileNotFoundError:
            documents[name] = {'exists': False}
    script = """set -e
cd /mnt/storage
source /mnt/storage/competition_setup/env.sh
python - <<'PY'
import json,subprocess,pathlib,shutil,sys
def run(args):
 p=subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
 return {'rc':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
processes=run(['ps','-eo','pid,ppid,etimes,args'])
related=[line for line in processes['stdout'].splitlines() if any(x in line for x in ['baseline_server_batch.py','server_time2d_batch.py','server_native15_batch.py','pingpang/run.py','basketball/run.py'])]
print(json.dumps({'cwd':str(pathlib.Path.cwd()),'python':sys.executable,'git_status':run(['git','status','--porcelain']),'git_branch':run(['git','branch','--show-current']),'git_head':run(['git','rev-parse','HEAD']),'gpu_list':run(['nvidia-smi','-L']),'gpu_compute':run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']),'related_processes':related,'free_bytes':shutil.disk_usage('/mnt/storage').free,'target_exists':pathlib.Path('""" + BASE + """').exists()},ensure_ascii=False))
PY
"""
    out = remote(client, script, 'server_preflight_command.json')
    result = json.loads(out.strip().splitlines()[-1])
    result['documents'] = documents
    save('server_preflight.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def deploy(client):
    archive = EXP / 'versions/baseline_server_native121_payload_v001.zip'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PAYLOAD_SHA:
        raise ValueError('Local payload changed')
    remote(client, "python - <<'PY'\nfrom pathlib import Path\np=Path(" + repr(BASE) + "); assert not p.exists(); p.mkdir(parents=True)\nPY", 'deployment_mkdir.json')
    sftp = client.open_sftp()
    transferred, last = 0, time.monotonic()
    with archive.open('rb') as source, sftp.open(BASE + '/payload.zip.partial', 'wx') as target:
        target.set_pipelined(True)
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            target.write(chunk)
            transferred += len(chunk)
            if time.monotonic() - last > 10:
                print(json.dumps({'upload_bytes': transferred, 'total': archive.stat().st_size}), flush=True)
                last = time.monotonic()
    sftp.rename(BASE + '/payload.zip.partial', BASE + '/payload.zip')
    unpack(client)


def unpack(client):
    script = """set -e
source /mnt/storage/competition_setup/env.sh
python - <<'PY'
from pathlib import Path,PurePosixPath
import zipfile,json,hashlib,stat
base=Path(""" + repr(BASE) + """)
p=base/'payload.zip'
assert hashlib.sha256(p.read_bytes()).hexdigest()==""" + repr(PAYLOAD_SHA) + """
with zipfile.ZipFile(p) as z:
 names=z.namelist(); assert len(names)==len(set(names))==191
 assert z.testzip() is None
 m=json.loads(z.read('PAYLOAD_MANIFEST.json'))
 assert set(names)=={'PAYLOAD_MANIFEST.json'}|{r['path'] for r in m['files']}
 for row in m['files']:
  rel=PurePosixPath(row['path']); assert not rel.is_absolute() and '..' not in rel.parts and '\\\\' not in row['path']
  info=z.getinfo(row['path']); assert not stat.S_ISLNK(info.external_attr>>16)
  data=z.read(row['path']); assert len(data)==row['bytes'] and hashlib.sha256(data).hexdigest()==row['sha256']
  target=base/rel; target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as f: f.write(data)
 (base/'PAYLOAD_MANIFEST.json').write_bytes(z.read('PAYLOAD_MANIFEST.json'))
receipt={'payload_sha256':""" + repr(PAYLOAD_SHA) + """,'members_verified':len(names),'videos':m['videos'],'frames_each_arm':m['runtime_frames'],'server_shared_AGENTS_missing':not Path('/mnt/storage/AGENTS.md').exists(),'shared_git_and_default_unchanged':True}
(base/'deployment_receipt.json').write_text(json.dumps(receipt,indent=2)+'\\n')
print(json.dumps(receipt))
PY
"""
    print(remote(client, script, 'deployment_unpack_v002.json'), flush=True)
    remote(client, "set -e\nsource /mnt/storage/competition_setup/env.sh\ncd /mnt/storage/participant\npython pingpang/integrity.py --verify\npython basketball/integrity.py --verify\npython pingpang/scripts/check_env.py\npython basketball/scripts/check_env.py", 'shared_official_preflight.json')


def launch(client):
    sftp = client.open_sftp()
    sftp.mkdir(BASE + '/rules')
    # Preserve the pre-existing deletion of shared AGENTS; use an explicit snapshot.
    current_rules = (EXP.parents[1] / 'AGENTS.md').read_bytes()
    with sftp.open(BASE + '/rules/AGENTS.md', 'wx') as f:
        f.write(current_rules)
    with sftp.open('/mnt/storage/STATUS.md', 'rb') as f:
        old_status = f.read()
    note = ('2026-11-02 stage1 native121 S0/P1 batch starting in ' + BASE +
            '; 121 development / original confirmation33 evaluation-only / public15 exposed development reference. '
            'Explicit current rules snapshot under this batch rules/AGENTS.md; shared AGENTS deletion preserved. '
            'CPU decoder + GPU model, two arms19778 frames each, no training/default changes. Do not duplicate.\n\n').encode()
    with sftp.open(BASE + '/rules/STATUS.md', 'wx') as f:
        f.write(note + old_status)
    with sftp.open(BASE + '/server_STATUS_before.md', 'wx') as f:
        f.write(old_status)
    b = BASE + '/research_foundation'
    args = ['python', '-B', b + '/code/baseline_server_batch.py', '--profile', 'native121',
            '--version', b + '/versions/v001', '--input', b + '/input/native121',
            '--native-index', b + '/input/native121/native_index.json', '--development-ids', b + '/data/development_videos.json',
            '--protected-ids', b + '/data/protected_videos.json', '--server-root', BASE + '/rules',
            '--output', BASE + '/run_native121', '--execute']
    launcher = '#!/usr/bin/env bash\nset -e\nsource /mnt/storage/competition_setup/env.sh\ncd /mnt/storage\nexport PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1\nexec ' + shlex.join(args) + '\n'
    with sftp.open(BASE + '/launch.sh', 'wx') as f:
        f.write(launcher.encode())
    cmd = 'set -e\ntest ! -e ' + shlex.quote(BASE + '/launcher.pid') + '\ntest ! -e ' + shlex.quote(BASE + '/run_native121') + '\nnohup bash ' + shlex.quote(BASE + '/launch.sh') + ' >' + shlex.quote(BASE + '/launcher.log') + ' 2>&1 </dev/null &\necho $!'
    pid = int(remote(client, cmd, 'launch_command.json').strip())
    with sftp.open(BASE + '/launcher.pid', 'wx') as f:
        f.write((str(pid) + '\n').encode())
    with sftp.open('/mnt/storage/STATUS.md', 'rb') as f:
        if f.read() != old_status:
            raise RuntimeError('Shared STATUS changed; batch is running but status update requires reconciliation')
    with sftp.open('/mnt/storage/STATUS.md', 'wb') as f:
        f.write(note + old_status)
    result = {'pid': pid, 'server_base': BASE, 'command': args, 'rule_source': 'explicit isolated snapshot of current user-authorized rules; shared deletion preserved', 'server_status_prepend': True}
    save('launch_receipt.json', result)
    print(json.dumps(result), flush=True)


def poll(client):
    script = "python - <<'PY'\nfrom pathlib import Path\nimport json,subprocess\nb=Path(" + repr(BASE) + ")\nr=b/'run_native121'\nd={'gpu':subprocess.getoutput('nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader')}\np=r/'batch_status.json'\nd['batch']=json.loads(p.read_text()) if p.exists() else None\nd['log_tail']=(b/'launcher.log').read_text(errors='replace')[-3500:]\nfor name in ['S0','S1']:\n q=r/name/'console.log'\n if q.exists(): d[name+'_log_tail']=q.read_text(errors='replace')[-1800:]\nprint(json.dumps(d))\nPY"
    raw = remote(client, script, 'poll_' + str(time.time_ns()) + '.json')
    data = json.loads(raw)
    batch = data.get('batch') or {}
    print(json.dumps({'gpu': data['gpu'], 'status': batch.get('status'), 'completed': batch.get('completed'), 'model_runs': batch.get('model_runs'), 'arms': [{k:v for k,v in a.items() if k not in ('probe','command')} for a in batch.get('arms',[])], 'error': batch.get('error'), 'log_tail': data.get('log_tail'), 'S0_log_tail': data.get('S0_log_tail'), 'S1_log_tail': data.get('S1_log_tail')}, ensure_ascii=False), flush=True)


def collect(client):
    script = """set -e
source /mnt/storage/competition_setup/env.sh
python - <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,subprocess
b=Path(""" + repr(BASE) + """); r=b/'run_native121'; v=b/'research_foundation/versions/v001'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
assert (r/'exit_code.txt').is_file() and (r/'evidence_receipt.json').is_file(), 'batch still running or archive incomplete'
status=json.loads((r/'batch_status.json').read_text())
manifest=json.loads((v/'runtime_manifest.json').read_text())
files=[]
for row in manifest['files']:
 p=v/'participant'/row['path']; files.append({'path':row['path'],'sha256':sha(p),'bytes':p.stat().st_size})
engines=[]
for arm in ['S0','S1']:
 for p in sorted((r/arm/'trt_cache').rglob('*.engine')):
  engines.append({'arm':arm,'path':p.relative_to(r/arm/'trt_cache').as_posix(),'sha256':sha(p),'bytes':p.stat().st_size})
final={'batch_status_sha256':sha(r/'batch_status.json'),'runtime_manifest_sha256':sha(v/'runtime_manifest.json'),'runtime_files':len(files),'files':files,'engines':engines,'checked_after_batch':True,'launcher_pidfile_mtime_utc':datetime.fromtimestamp((b/'launcher.pid').stat().st_mtime,timezone.utc).isoformat(),'batch_status_mtime_utc':datetime.fromtimestamp((r/'batch_status.json').stat().st_mtime,timezone.utc).isoformat(),'collected_utc':datetime.now(timezone.utc).isoformat(),'gpu_compute':subprocess.getoutput('nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader')}
target=b/'final_assets.json'; assert not target.exists(); target.write_text(json.dumps(final,indent=2)+'\\n')
note=('2026-11-02 stage1 native121 batch finished; completed='+str(status.get('completed'))+', exit='+str(status.get('exit_code'))+', model runs='+str(status.get('model_runs'))+', raw-ball equal='+str(status.get('raw_ball_stream_identical'))+'. Evidence collection/local native-event evaluation in progress; do not rerun. '+str(b)+'\\n\\n').encode()
p=Path('/mnt/storage/STATUS.md'); old=p.read_bytes(); p.write_bytes(note+old)
print(json.dumps({'completed':status.get('completed'),'exit_code':status.get('exit_code'),'final_assets_sha256':sha(target),'gpu_compute':final['gpu_compute'],'evidence_receipt':json.loads((r/'evidence_receipt.json').read_text())['sha256']}))
PY
"""
    result = json.loads(remote(client, script, 'collection_command.json').strip().splitlines()[-1])
    sftp = client.open_sftp()
    for name, remote_path in [('evidence.zip', BASE + '/run_native121/evidence.zip'),
                              ('evidence_receipt.json', BASE + '/run_native121/evidence_receipt.json'),
                              ('final_assets.json', BASE + '/final_assets.json'),
                              ('deployment_receipt.json', BASE + '/deployment_receipt.json')]:
        if (LOCAL / name).exists():
            raise FileExistsError(name)
        sftp.get(remote_path, str(LOCAL / name))
    assert hashlib.sha256((LOCAL/'evidence.zip').read_bytes()).hexdigest() == result['evidence_receipt']
    assert hashlib.sha256((LOCAL/'final_assets.json').read_bytes()).hexdigest() == result['final_assets_sha256']
    save('collection_receipt.json', result)
    print(json.dumps(result), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=('preflight', 'deploy', 'unpack', 'launch', 'poll', 'collect'))
    a = ap.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    password = os.environ.pop('MCLOUD_SSH_PASSWORD')
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect('183.222.230.12', port=58340, username='root', password=password,
                       look_for_keys=False, allow_agent=False, timeout=25, auth_timeout=25)
        password = None
        globals()[a.action](client)
    finally:
        client.close()


if __name__ == '__main__':
    main()
