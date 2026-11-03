"""Bounded prepared jobs over one SSH session; passwords remain in memory."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
from pathlib import Path, PurePosixPath
import shlex
import sys
import time
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
CONFIG = EXP / 'data/server_jobs_v001.json'
ALLOWED = {'public', 'reference'}
COMMANDS = {
    'public': {
        'verify_command': ['python','-B','code/check_public_payload.py','.'],
        'execute_command': ['python','-u','-B','bundle/code/public_heads_batch.py','--bundle-root','bundle','--output','runs/public_heads_v001','--engine-cache','/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache','--timeout-sec','300','--execute'],
        'status_paths': ['runs/public_heads_v001/batch_receipt.json'], 'timeout_seconds': 1800},
    'reference': {
        'verify_command': ['python','-B','code/reference_bundle.py','--verify','.'],
        'execute_command': ['python','-u','-B','bundle/code/server_reference_batch.py','--bundle-root','bundle','--output','runs/reference_compare_v001','--execute'],
        'status_paths': ['runs/reference_compare_v001/batch_status.json'], 'timeout_seconds': 1200}}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def safe(name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts or str(p) != name or ':' in name or '\\' in name:
        raise ValueError('Unsafe payload path')
    return p


def save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')


def job(name):
    if name not in ALLOWED:
        raise ValueError('Unknown job')
    cfg = json.loads(CONFIG.read_text(encoding='utf-8'))['jobs'][name]
    archive = ROOT / cfg['archive_local_path']
    safe(cfg['archive_local_path'])
    if archive.stat().st_size != cfg['archive_bytes'] or sha(archive) != cfg['archive_sha256']:
        raise ValueError('Sealed archive changed')
    base = PurePosixPath(cfg['server_base'])
    expected = PurePosixPath('/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches')
    if base.parent != expected or base.name != name + '_v001':
        raise ValueError('Remote job root differs')
    if not 60 <= cfg['timeout_seconds'] <= 1800 or not cfg['execute_command']:
        raise ValueError('Unbounded job')
    if any(cfg[key] != value for key, value in COMMANDS[name].items()):
        raise ValueError('Job command/status path or budget differs from fixed scope')
    with zipfile.ZipFile(archive) as z:
        doc = json.loads(z.read('PAYLOAD_MANIFEST.json'))
        rows = {r['path']: r for r in doc['files']}
        if len(rows) != len(doc['files']) or set(z.namelist()) != set(rows) | {'PAYLOAD_MANIFEST.json'}:
            raise ValueError('Payload inventory mismatch')
        for n in z.namelist():
            safe(n)
    return cfg


def journal(name, action, doc):
    save(EXP / 'runs' / ('server_' + name + '_v001') / (action + '_' + stamp() + '.json'), doc)


def remote(client, name, action, code, timeout=180):
    script = "source /mnt/storage/competition_setup/env.sh\ncd /mnt/storage\npython -B - <<'ROUND_REMOTE_PY'\n" + code + '\nROUND_REMOTE_PY\n'
    _, out, err = client.exec_command('bash -lc ' + shlex.quote(script), timeout=timeout)
    stdout, stderr = out.read().decode('utf-8', 'replace'), err.read().decode('utf-8', 'replace')
    rc = out.channel.recv_exit_status()
    journal(name, action, {'exit_code': rc, 'stdout': stdout, 'stderr': stderr})
    if rc != 0:
        raise RuntimeError(f'{action} failed ({rc}): {stderr[-1500:]} {stdout[-1500:]}')
    return json.loads(stdout.strip().splitlines()[-1])


def preflight(client, name, cfg):
    copies = []
    with client.open_sftp() as sftp:
        for filename in ('AGENTS.md', 'STATUS.md'):
            try:
                with sftp.open('/mnt/storage/' + filename, 'rb') as f:
                    blob = b''.join(f.readline() for _ in range(8)) if filename == 'STATUS.md' else f.read()
            except FileNotFoundError:
                copies.append({'name': filename, 'exists': False})
                continue
            path = EXP / 'runs' / ('server_' + name + '_v001') / (filename + '_' + stamp() + '.txt')
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as f:
                f.write(blob)
            copies.append({'name': filename, 'exists': True, 'copy': str(path), 'scope': 'first8lines' if filename == 'STATUS.md' else 'full', 'sha256': hashlib.sha256(blob).hexdigest()})
    code = '''import json,subprocess,os
from pathlib import Path
def run(a):
 p=subprocess.run(a,capture_output=True,text=True);return dict(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
gpu=run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])
related=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit() or int(p.name)==os.getpid():continue
 try:args=(p/'cmdline').read_bytes().decode('utf-8','replace').split(chr(0))
 except (OSError,ProcessLookupError):continue
 scripts=[Path(a).name for a in args if a.endswith('.py') and (Path(a).name=='run.py' or any(t in Path(a).name for t in ('server_','public_','public15_','pose_probe','pts_','reference_','heads_')))]
 if scripts:related.append(dict(pid=int(p.name),scripts=scripts))
print(json.dumps(dict(gpu=gpu,related=related,git_status=run(['git','status','--short']),git_head=run(['git','rev-parse','HEAD']),base_exists=Path(BASE).exists(),ready=not gpu['stdout'].strip() and gpu['exit_code']==0 and not related)))
'''.replace('Path(BASE)', 'Path(' + repr(cfg['server_base']) + ')')
    result = remote(client, name, 'preflight', code)
    result['rule_copies'] = copies
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def deploy(client, name, cfg, resume=False):
    identity = {'sha256': cfg['archive_sha256'], 'bytes': cfg['archive_bytes']}
    code = '''from pathlib import Path
import json,hashlib
b=Path(BASE);identity=__UPLOAD_SPEC__
if RESUME:
 assert b.is_dir() and json.loads((b/'UPLOAD_IDENTITY.json').read_text())==identity
else:
 b.mkdir(parents=True,exist_ok=False);(b/'UPLOAD_IDENTITY.json').write_text(json.dumps(identity))
assert not (b/'payload.zip').exists() and not (b/'PAYLOAD_MANIFEST.json').exists()
p=b/'payload.zip.partial';h=hashlib.sha256();n=p.stat().st_size if p.exists() else 0
assert n<=identity['bytes']
if p.exists():
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
print(json.dumps(dict(offset=n,prefix_sha256=h.hexdigest())))
'''.replace('Path(BASE)', 'Path(' + repr(cfg['server_base']) + ')').replace('__UPLOAD_SPEC__', repr(identity)).replace('RESUME', repr(resume))
    state = remote(client, name, 'upload_prepare', code)
    archive = ROOT / cfg['archive_local_path']
    with archive.open('rb') as f:
        h, remaining = hashlib.sha256(), state['offset']
        while remaining:
            block = f.read(min(1048576, remaining))
            if not block: raise ValueError('Prefix exceeds local archive')
            h.update(block); remaining -= len(block)
    if h.hexdigest() != state['prefix_sha256']:
        raise ValueError('Partial upload identity mismatch; preserve failure')
    started, last = time.perf_counter(), time.perf_counter()
    sent = state['offset']
    with client.open_sftp() as sftp, archive.open('rb') as source:
        sftp.get_channel().settimeout(120)
        with sftp.open(cfg['server_base'] + '/payload.zip.partial', 'r+b' if sent else 'wb') as target:
            target.set_pipelined(True); target.seek(sent); source.seek(sent)
            for block in iter(lambda: source.read(1048576), b''):
                target.write(block); sent += len(block)
                if time.perf_counter() - last >= 4 or sent == cfg['archive_bytes']:
                    print(json.dumps({'job': name, 'submitted_bytes': sent, 'total_bytes': cfg['archive_bytes'], 'seconds': round(time.perf_counter()-started,1)}), flush=True)
                    last = time.perf_counter()
            target.flush()
    code = '''from pathlib import Path,PurePosixPath
import hashlib,json,zipfile,stat,subprocess
b=Path(BASE);p=b/'payload.zip.partial'
assert p.stat().st_size==SIZE and hashlib.sha256(p.read_bytes()).hexdigest()==SHA
p.rename(b/'payload.zip');bundle=b/'bundle';bundle.mkdir(exist_ok=False)
with zipfile.ZipFile(b/'payload.zip') as z:
 names=z.namelist();doc=json.loads(z.read('PAYLOAD_MANIFEST.json'));rows={r['path']:r for r in doc['files']}
 assert len(names)==len(set(names)) and len(rows)==len(doc['files']) and set(names)==set(rows)|{'PAYLOAD_MANIFEST.json'} and z.testzip() is None
 for n in names:
  r=PurePosixPath(n);assert not r.is_absolute() and '..' not in r.parts and str(r)==n and ':' not in n and chr(92) not in n
  assert stat.S_IFMT(z.getinfo(n).external_attr>>16) in (0,stat.S_IFREG)
  data=z.read(n)
  if n in rows:assert len(data)==rows[n]['bytes'] and hashlib.sha256(data).hexdigest()==rows[n]['sha256']
  target=bundle/n;assert target.resolve().is_relative_to(bundle.resolve()) and not target.exists()
  target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as f:f.write(data)
v=subprocess.run(VERIFY,cwd=bundle,capture_output=True,text=True,timeout=180)
(b/'deploy_verify.json').write_text(json.dumps(dict(exit_code=v.returncode,stdout=v.stdout,stderr=v.stderr)))
assert v.returncode==0,(v.stdout,v.stderr)
print(json.dumps(dict(deployed=True,members=len(names),verify_stdout=v.stdout,archive_sha256=SHA)))
'''.replace('Path(BASE)', 'Path(' + repr(cfg['server_base']) + ')').replace('SIZE', str(cfg['archive_bytes'])).replace('SHA', repr(cfg['archive_sha256'])).replace('VERIFY', repr(cfg['verify_command']))
    print(json.dumps(remote(client, name, 'deploy_verify', code, 300), ensure_ascii=False), flush=True)


def launch(client, name, cfg):
    checks = preflight(client, name, cfg)
    if not checks['ready']:
        raise RuntimeError('GPU or related task occupied; do not launch')
    base = cfg['server_base']
    command = shlex.join(cfg['execute_command'])
    script = f'''#!/usr/bin/env bash
set -u
source /mnt/storage/competition_setup/env.sh
cd {shlex.quote(base)}
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
start=$(date +%s%N)
timeout --signal=TERM --kill-after=30s {cfg['timeout_seconds']}s {command}
rc=$?
finish=$(date +%s%N)
printf '%s\\n' "$rc" > runs/launcher_exit_code.txt
python -B - "$start" "$finish" "$rc" <<'TIMING_PY'
from pathlib import Path
import json,sys
Path('runs/launcher_timing.json').write_text(json.dumps(dict(process_wall_seconds=(int(sys.argv[2])-int(sys.argv[1]))/1e9,exit_code=int(sys.argv[3]),scope='outer whole process including imports, preflight, decoding, inference and cleanup'))+'\\n')
TIMING_PY
exit "$rc"
'''
    # Actual newline escapes, not literal backslash-n in recorded receipts.
    script = script.replace("'%s\\\\n'", "'%s\\n'").replace("+'\\\\n'", "+'\\n'")
    code = '''from pathlib import Path
import json,hashlib,subprocess
b=Path(BASE)
assert json.loads((b/'deploy_verify.json').read_text())['exit_code']==0
for row in json.loads((b/'bundle/PAYLOAD_MANIFEST.json').read_text())['files']:
 p=b/'bundle'/row['path'];assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
assert not (b/'runs').exists();(b/'runs').mkdir()
p=b/'launch.sh';p.write_text(SCRIPT)
with (b/'runs/launcher.log').open('wb') as log:
 proc=subprocess.Popen(['bash',str(p)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(b/'runs/launcher.pid').write_text(str(proc.pid))
print(json.dumps(dict(pid=proc.pid,launcher_sha256=hashlib.sha256(p.read_bytes()).hexdigest())))
'''.replace('Path(BASE)', 'Path(' + repr(base) + ')').replace('SCRIPT', repr(script))
    print(json.dumps(remote(client, name, 'launch', code)), flush=True)


def poll(client, name, cfg):
    code = '''from pathlib import Path
import json,subprocess
b=Path(BASE);out={}
for name in ['runs/launcher_exit_code.txt','runs/launcher_timing.json']+STATUSES:
 p=b/name
 if p.exists():
  try:out[name]=json.loads(p.read_text())
  except json.JSONDecodeError:out[name]='being written'
p=b/'runs/launcher.log'
if p.exists():out['log_tail']=p.read_text(errors='replace')[-1800:]
p=b/'runs/launcher.pid'
if p.exists():out['launcher_state']=subprocess.run(['ps','-p',p.read_text().strip(),'-o','pid,ppid,etimes,stat,args'],capture_output=True,text=True).stdout
print(json.dumps(out))
'''.replace('Path(BASE)', 'Path(' + repr(cfg['server_base']) + ')').replace('STATUSES', repr(cfg['status_paths']))
    print(json.dumps(remote(client, name, 'poll', code), ensure_ascii=False), flush=True)


def collect(client, name, cfg):
    token = stamp()
    code = '''from pathlib import Path
import json,hashlib,subprocess,zipfile
b=Path(BASE);p=b/'runs/launcher.pid';pid=p.read_text().strip()
state=subprocess.run(['ps','-p',pid,'-o','stat='],capture_output=True,text=True)
assert state.returncode!=0 or state.stdout.strip().startswith('Z'),'Launcher is active'
assert (b/'runs/launcher_exit_code.txt').exists(),'Missing actual exit receipt'
rows=[];excluded=[];files=[]
allowed={'.json','.jsonl','.txt','.log','.md','.pid','.csv','.npz','.npy','.py','.sh'}
for p in sorted((b/'runs').rglob('*')):
 if not p.is_file():continue
 assert not p.is_symlink()
 row=dict(path=p.relative_to(b).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
 if p.suffix in allowed and p.stat().st_size<50000000:rows.append(row);files.append(p)
 else:row['reason']='large or runtime binary asset retained remotely';excluded.append(row)
archive=b/('evidence_'+TOKEN+'.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,p.relative_to(b).as_posix())
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)
doc=dict(files=rows,excluded=excluded,archive=archive.name,archive_bytes=archive.stat().st_size,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),launcher_exit_code=int((b/'runs/launcher_exit_code.txt').read_text()),gpu_after=dict(exit_code=gpu.returncode,stdout=gpu.stdout,stderr=gpu.stderr))
receipt=b/('collection_'+TOKEN+'.json');receipt.write_text(json.dumps(doc,indent=2)+'\\n')
print(json.dumps(dict(receipt=receipt.name,receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),**doc)))
'''.replace('Path(BASE)', 'Path(' + repr(cfg['server_base']) + ')').replace('TOKEN', repr(token))
    info = remote(client, name, 'collect_freeze', code, 300)
    dest = EXP / 'runs' / ('server_' + name + '_v001') / ('collection_' + token)
    dest.mkdir(parents=True, exist_ok=False)
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(120)
        for n, digest in ((info['archive'], info['archive_sha256']), (info['receipt'], info['receipt_sha256'])):
            safe(n);sftp.get(cfg['server_base']+'/'+n, str(dest/n))
            if sha(dest/n)!=digest:raise ValueError('Evidence download SHA mismatch')
    rows = {r['path']:r for r in info['files']}
    with zipfile.ZipFile(dest/info['archive']) as z:
        if z.testzip() is not None or len(z.namelist())!=len(rows) or set(z.namelist())!=set(rows):
            raise ValueError('Evidence CRC/inventory mismatch')
        for n in z.namelist():
            safe(n)
            if not n.startswith('runs/'):raise ValueError('Evidence outside independent runs')
            data=z.read(n)
            if len(data)!=rows[n]['bytes'] or hashlib.sha256(data).hexdigest()!=rows[n]['sha256']:
                raise ValueError('Evidence member SHA differs')
            p=dest/'extracted'/n;p.parent.mkdir(parents=True,exist_ok=True)
            with p.open('xb') as f:f.write(data)
    result={'collection':str(dest),'verified_members':len(rows),'excluded_remote_files':len(info['excluded']),'launcher_exit_code':info['launcher_exit_code'],'gpu_after':info['gpu_after']}
    journal(name,'collection_verified',result)
    print(json.dumps(result,ensure_ascii=False),flush=True)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--check',action='store_true')
    a=ap.parse_args()
    if a.check:
        import ast
        ast.parse(Path(__file__).read_text(encoding='utf-8'))
        configs={n:job(n)['archive_sha256'] for n in sorted(ALLOWED)} if CONFIG.exists() else {}
        print(json.dumps({'syntax_valid':True,'sealed_jobs':configs,'network_calls':0}));return
    configs={n:job(n) for n in sorted(ALLOWED)}
    sys.path.insert(0,str(Path.home()/'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko
    client=paramiko.SSHClient();known=Path.home()/'.ssh/known_hosts'
    if not known.is_file():raise ValueError('Existing known_hosts required')
    client.load_system_host_keys(str(known));client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password=getpass.getpass('SSH password (memory only, not logged): ')
    try:
        client.connect('183.222.230.12',port=58340,username='root',password=password,allow_agent=False,look_for_keys=False,timeout=25,auth_timeout=25)
        password=None;client.get_transport().set_keepalive(30)
        print('CONNECTED. Commands: public|reference preflight/deploy/resume/launch/poll/collect; close',flush=True)
        for line in sys.stdin:
            parts=line.strip().split()
            if parts==['close']:
                print(json.dumps(remote(client,'session','close',"import subprocess,json\np=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)\nprint(json.dumps(dict(gpu=p.stdout,exit_code=p.returncode,instance_power_control=False)))")),flush=True)
                break
            try:
                if len(parts)!=2 or parts[0] not in ALLOWED or parts[1] not in {'preflight','deploy','resume','launch','poll','collect'}:
                    raise ValueError('Unknown bounded command')
                name,action=parts;cfg=configs[name]
                if action=='resume':deploy(client,name,cfg,resume=True)
                else:globals()[action](client,name,cfg)
            except Exception as exc:
                print(json.dumps({'error_type':type(exc).__name__,'error':str(exc)}),flush=True)
            print('READY',flush=True)
    finally:
        password=None;client.close()


if __name__=='__main__':main()
