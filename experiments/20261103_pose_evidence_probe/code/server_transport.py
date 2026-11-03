"""Bounded transport for the sealed pose batch; password stays in process memory."""
import getpass
import hashlib
import json
from pathlib import Path
import re
import shlex
import sys
from datetime import datetime, timezone

sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
import paramiko

EXP = Path(__file__).resolve().parents[1]
LOCAL = EXP / 'runs/server_pose_v001'
BASE = '/mnt/storage/experiments/20261103_pose_evidence_probe/server_batches/pose_v001'
NATIVE = '/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/research_foundation/input/native121'
ZIP_SHA = '2208cb7bdf4a1cedb91a97c52dcbd37c514be2e94c37064627daab3ac283807c'


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def save(name, value):
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / name).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, indent=2)
        f.write('\n')


def remote(c, script, name):
    _, out, err = c.exec_command('bash -lc ' + shlex.quote(script), timeout=300)
    stdout, stderr = out.read().decode('utf-8', 'replace'), err.read().decode('utf-8', 'replace')
    rc = out.channel.recv_exit_status()
    stdout = re.sub(r'(--(?:NotebookApp|ServerApp)\.token=)\S+', r'\1<redacted>', stdout)
    save(name, dict(exit_code=rc, stdout=stdout, stderr=stderr))
    if rc:
        raise RuntimeError(f'{name}: exit={rc}; {stderr[-1800:]}; {stdout[-1800:]}')
    return stdout


def py_remote(c, code, name, env=False):
    prefix = 'source /mnt/storage/competition_setup/env.sh\n' if env else ''
    return remote(c, prefix + "cd /mnt/storage\npython - <<'PY'\n" + code + '\nPY\n', name)


def read_rules(c):
    path='/mnt/storage/experiments/20261102_p1_time_selection/server_batches/pts_abba_v001/rules/AGENTS.md'
    with c.open_sftp() as s:
        with s.open(path,'rb') as f: b=f.read()
    (LOCAL / ('prior_rules_'+stamp()+'.md')).write_bytes(b)
    print(path+'\n'+b.decode('utf-8'),flush=True)


def inspect(c):
    code = """import json,pathlib,os
paths=['/','/mnt','/mnt/storage','/root','/participant','/opt/conda/envs']
for q in paths:
 p=pathlib.Path(q)
 try: print(json.dumps(dict(path=q,resolved=str(p.resolve()),exists=p.exists(),entries=[x.name for x in p.iterdir()][:50] if p.is_dir() else None)))
 except Exception as e: print(json.dumps(dict(path=q,error=str(e))))
"""
    print(remote(c, "python - <<'PY'\n"+code+"\nPY\n", 'inspect_'+stamp()+'.json'),flush=True)


def preflight(c):
    tag = stamp()
    with c.open_sftp() as s:
        for name in ('AGENTS.md', 'STATUS.md'):
            try:
                with s.open('/mnt/storage/' + name, 'rb') as f:
                    b = f.read()
            except FileNotFoundError:
                print(name + ': MISSING', flush=True)
                continue
            (LOCAL / (tag + '_' + name)).write_bytes(b)
            text = b.decode('utf-8')
            print(name + '\n' + (text if name == 'AGENTS.md' else '\n'.join(text.splitlines()[:16])), flush=True)
    code = '''import json, pathlib, subprocess, shutil
def run(a):
 p=subprocess.run(a,capture_output=True,text=True);return dict(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
processes=run(['ps','-eo','pid,ppid,etimes,args'])['stdout'].splitlines()
related=[x for x in processes if any(k in x for k in ['pose_probe.py','launch_probe.sh','pts_server_batch.py','baseline_server_batch.py','pingpang/run.py','basketball/run.py']) and 'bash -lc' not in x]
import torch,torchvision,av,numpy
print(json.dumps(dict(git_status=run(['git','status','--short']),branch=run(['git','branch','--show-current']),head=run(['git','rev-parse','HEAD']),gpu=run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']),related=related,free_bytes=shutil.disk_usage('/mnt/storage').free,target_exists=pathlib.Path(BASE).exists(),native_exists=pathlib.Path(NATIVE).exists(),torch=torch.__version__,torchvision=torchvision.__version__,av=av.__version__,numpy=numpy.__version__)))
'''.replace('pathlib.Path(BASE)', 'pathlib.Path(' + repr(BASE) + ')').replace('pathlib.Path(NATIVE)', 'pathlib.Path(' + repr(NATIVE) + ')')
    print(py_remote(c, code, tag + '_preflight.json', env=True), flush=True)


def deploy(c):
    archive = EXP / 'cache/pose_payload_v001.zip'
    if sha(archive) != ZIP_SHA:
        raise ValueError('Local sealed archive changed')
    py_remote(c, f"from pathlib import Path\np=Path({BASE!r});p.mkdir(parents=True,exist_ok=False)", 'deploy_mkdir.json')
    last = [-1]
    def progress(done, total):
        part = int(done / total * 10)
        if part > last[0]:
            last[0] = part
            print(json.dumps(dict(upload_percent=min(100, part * 10))), flush=True)
    with c.open_sftp() as s:
        s.put(str(archive), BASE + '/payload.zip', callback=progress, confirm=True)
    code = '''from pathlib import Path,PurePosixPath
import hashlib,json,zipfile,subprocess
b=Path(BASE);p=b/'payload.zip'
assert hashlib.sha256(p.read_bytes()).hexdigest()==SHA
with zipfile.ZipFile(p) as z:
 names=z.namelist();assert len(names)==len(set(names))==11
 for n in names:
  q=PurePosixPath(n);assert not q.is_absolute() and '..' not in q.parts and ':' not in n and '\\\\' not in n
  assert (b/n).resolve().is_relative_to(b.resolve()) and not (b/n).exists()
 assert z.testzip() is None
 z.extractall(b)
subprocess.run(['python','-B',str(b/'code/check_payload.py'),str(b)],check=True)
print(json.dumps(dict(archive_sha256=SHA,files=11,base=str(b))))
'''.replace('Path(BASE)', 'Path(' + repr(BASE) + ')').replace('SHA', repr(ZIP_SHA))
    print(py_remote(c, code, 'deploy_verify.json', env=True), flush=True)
    with c.open_sftp() as s:
        s.mkdir(BASE + '/rules')
        sources=[(EXP.parents[1]/'AGENTS.md','rules/AGENTS.md'),(EXP/'实验记录.md','rules/experiment_record_local_prep.md'),(EXP/'code/launch_probe_server_v002.sh','launch_probe_server_v002.sh')]
        rows=[]
        for source,relative in sources:
            data=source.read_bytes()
            with s.open(BASE+'/'+relative,'wx') as f:f.write(data)
            with s.open(BASE+'/'+relative,'rb') as f:assert hashlib.sha256(f.read()).hexdigest()==hashlib.sha256(data).hexdigest()
            rows.append(dict(path=relative,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
        save('server_adapter_receipt.json',dict(reason='Shared AGENTS deletion pre-existed; preserve it and use explicit current rules snapshot. Only launcher metadata hashing path changed.',files=rows,original_payload_unchanged=True))
    print('Isolated rules and metadata-only launcher verified.',flush=True)



def launch(c):
    q = shlex.quote
    script = 'set -e\nmkdir ' + q(BASE + '/runs') + '\nnohup bash ' + q(BASE + '/launch_probe_server_v002.sh') + ' ' + q(BASE) + ' ' + q(NATIVE) + ' ' + q(BASE + '/runs/probe_v001') + ' >' + q(BASE + '/runs/launcher_v001.log') + ' 2>&1 </dev/null &\necho $!\n'
    pid = int(remote(c, script, 'launch_command.json').strip())
    with c.open_sftp() as s:
        with s.open(BASE + '/runs/launcher_v001.pid', 'wx') as f:
            f.write((str(pid) + '\n').encode())
    save('launch_receipt.json', dict(pid=pid, server_base=BASE, launched_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(pid=pid, base=BASE)), flush=True)


def poll(c):
    code = '''from pathlib import Path
import json,subprocess
b=Path(BASE);r=b/'runs';out={}
for n in ['launcher_v001.log','probe_v001.preflight/exit_code.txt','probe_v001/run_status.json','probe_v001/exit_code.txt','probe_v001/console.log','probe_v001.preflight/torchvision.json']:
 p=r/n
 if p.exists():
  t=p.read_text(errors='replace');out[n]=json.loads(t) if n.endswith('.json') else t[-2500:]
for n in ['pose_outputs.jsonl','invocations.jsonl']:
 p=r/'probe_v001'/n
 if p.exists():
  with p.open() as f:out[n+'_rows']=sum(1 for line in f if line.strip())
p=r/'launcher_v001.pid'
if p.exists():out['launcher_process']=subprocess.run(['ps','-p',p.read_text().strip(),'-o','pid,etimes,stat,args'],capture_output=True,text=True).stdout
print(json.dumps(out))
'''.replace('Path(BASE)', 'Path(' + repr(BASE) + ')')
    print(py_remote(c, code, 'poll_' + stamp() + '.json'), flush=True)


def collect(c):
    code = '''from pathlib import Path
import json,hashlib,zipfile,subprocess
b=Path(BASE);r=b/'runs'
assert (r/'probe_v001.preflight/exit_code.txt').exists(),'Launcher not finished'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
 return h.hexdigest()
manifest=json.loads((b/'PAYLOAD_MANIFEST.json').read_text())
for x in manifest['files']:assert sha(b/x['path'])==x['sha256']
rows=[dict(path=p.relative_to(b).as_posix(),bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(r.rglob('*')) if p.is_file()]
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True);assert gpu.returncode==0
result=dict(files=rows,payload_assets_unchanged=True,gpu_compute=gpu.stdout,outer_exit=(r/'probe_v001.preflight/exit_code.txt').read_text().strip())
with (b/'evidence_receipt.json').open('x') as f:json.dump(result,f,indent=2)
with zipfile.ZipFile(b/'evidence.zip','x',zipfile.ZIP_DEFLATED) as z:
 for row in rows:z.write(b/row['path'],row['path'])
 z.write(b/'evidence_receipt.json','evidence_receipt.json')
print(json.dumps(dict(evidence_sha256=sha(b/'evidence.zip'),receipt_sha256=sha(b/'evidence_receipt.json'),files=len(rows),outer_exit=result['outer_exit'],gpu_compute=gpu.stdout)))
'''.replace('Path(BASE)', 'Path(' + repr(BASE) + ')')
    result = json.loads(py_remote(c, code, 'collect_command.json', env=True).strip().splitlines()[-1])
    with c.open_sftp() as s:
        for name, field in [('evidence.zip', 'evidence_sha256'), ('evidence_receipt.json', 'receipt_sha256')]:
            target = LOCAL / name
            if target.exists():
                raise FileExistsError(target)
            s.get(BASE + '/' + name, str(target))
            if sha(target) != result[field]:
                raise ValueError('Download identity mismatch')
    save('collection_receipt.json', result)
    print(json.dumps(result), flush=True)


def main():
    LOCAL.mkdir(parents=True, exist_ok=True)
    password = getpass.getpass('SSH password (not logged): ')
    c = paramiko.SSHClient()
    c.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
    c.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        c.connect('183.222.230.12', port=58340, username='root', password=password,
                  look_for_keys=False, allow_agent=False, timeout=25, auth_timeout=25)
        password = None
        print('CONNECTED. Actions: preflight deploy launch poll collect quit', flush=True)
        for line in sys.stdin:
            action = line.strip()
            if action == 'quit':
                break
            try:
                if action not in ('read_rules', 'inspect', 'preflight', 'deploy', 'launch', 'poll', 'collect'):
                    raise ValueError('Unknown bounded action')
                globals()[action](c)
            except Exception as error:
                print(json.dumps(dict(action=action, error_type=type(error).__name__, error=str(error))), flush=True)
            print('READY', flush=True)
    finally:
        password = None
        c.close()


if __name__ == '__main__':
    main()
