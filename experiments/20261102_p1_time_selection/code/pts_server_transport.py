"""Scoped transport for the already authorized PTS ABBA batch; env-only secret."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys

sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
import paramiko

EXP = Path(__file__).resolve().parents[1]
LOCAL = EXP / 'runs/server_pts_abba_v001'
BASE = '/mnt/storage/experiments/20261102_p1_time_selection/server_batches/pts_abba_v001'
PREVIOUS = '/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001'
PAYLOAD_SHA = '463760228d9cc486807fb67bc49257ded9f51b3a99058f72e032b49b65792e6a'


def save(name, data):
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL / name).open('x', encoding='utf-8') as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def remote(client, script, name):
    _, out, err = client.exec_command('bash -lc ' + shlex.quote(script), timeout=300)
    stdout, stderr = out.read().decode('utf-8', 'replace'), err.read().decode('utf-8', 'replace')
    rc = out.channel.recv_exit_status()
    # Do not persist incidental service credentials from process inventories.
    stdout = re.sub(r'(--(?:NotebookApp|ServerApp)\.token=)\S+', r'\1<redacted>', stdout)
    save(name, {'exit_code': rc, 'stdout': stdout, 'stderr': stderr})
    if rc:
        raise RuntimeError(f'{name} failed with exit {rc}: {stderr[-1200:]}')
    return stdout


def preflight(client):
    s = client.open_sftp()
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')
    docs = {}
    for name in ('AGENTS.md', 'STATUS.md'):
        try:
            with s.open('/mnt/storage/' + name, 'rb') as f:
                data = f.read()
            (LOCAL / (stamp + '_' + name)).write_bytes(data)
            docs[name] = {'exists': True, 'sha256': hashlib.sha256(data).hexdigest()}
            print(name + ':\n' + data.decode('utf-8')[:4500], flush=True)
        except FileNotFoundError:
            docs[name] = {'exists': False}
    script = """cd /mnt/storage
python - <<'PY'
import json,subprocess,pathlib,shutil
def run(a):
 p=subprocess.run(a,capture_output=True,text=True); return {'exit_code':p.returncode,'stdout':p.stdout,'stderr':p.stderr}
processes=run(['ps','-eo','pid,ppid,etimes,args'])['stdout'].splitlines()
related=[x for x in processes if any(k in x for k in ['pts_server_batch.py','baseline_server_batch.py','pingpang/run.py','basketball/run.py','baseline_inference_probe.py']) and 'bash -lc' not in x]
print(json.dumps({'git_status':run(['git','status','--short']),'branch':run(['git','branch','--show-current']),'head':run(['git','rev-parse','HEAD']),'gpu':run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']),'related':related,'free_bytes':shutil.disk_usage('/mnt/storage').free,'target_exists':pathlib.Path(BASE).exists()}))
PY
""".replace('pathlib.Path(BASE)', 'pathlib.Path(' + repr(BASE) + ')')
    result = json.loads(remote(client, script, stamp + '_preflight.json'))
    save(stamp + '_documents.json', docs)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def deploy(client):
    archive = EXP / 'versions/pts_server_payload_v002.zip'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != PAYLOAD_SHA:
        raise ValueError('Local sealed payload changed')
    remote(client, "python - <<'PY'\nfrom pathlib import Path\np=Path(" + repr(BASE) + ");assert not p.exists();p.mkdir(parents=True)\nPY", 'deploy_mkdir.json')
    s = client.open_sftp()
    with archive.open('rb') as src, s.open(BASE + '/payload.zip.partial', 'wx') as dst:
        dst.set_pipelined(True)
        for block in iter(lambda: src.read(1024*1024), b''):
            dst.write(block)
    s.rename(BASE + '/payload.zip.partial', BASE + '/payload.zip')
    script = """source /mnt/storage/competition_setup/env.sh
python - <<'PY'
from pathlib import Path,PurePosixPath
import hashlib,zipfile,json,stat
b=Path(BASE);p=b/'payload.zip'
assert hashlib.sha256(p.read_bytes()).hexdigest()==PAYLOAD_SHA
with zipfile.ZipFile(p) as z:
 names=z.namelist();assert len(names)==len(set(names))==69 and z.testzip() is None
 m=json.loads(z.read('PAYLOAD_MANIFEST.json'));assert set(names)=={'PAYLOAD_MANIFEST.json'}|{r['path'] for r in m['files']}
 for r in m['files']:
  q=PurePosixPath(r['path']);assert not q.is_absolute() and '..' not in q.parts and chr(92) not in r['path']
  assert not stat.S_ISLNK(z.getinfo(r['path']).external_attr>>16)
  data=z.read(r['path']);assert len(data)==r['bytes'] and hashlib.sha256(data).hexdigest()==r['sha256']
  target=b/q;target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as f:f.write(data)
 (b/'PAYLOAD_MANIFEST.json').write_bytes(z.read('PAYLOAD_MANIFEST.json'))
print(json.dumps({'verified_zip_members':69,'payload_sha256':PAYLOAD_SHA}))
PY
cd /mnt/storage/participant
python pingpang/integrity.py --verify
python basketball/integrity.py --verify
python pingpang/scripts/check_env.py
python basketball/scripts/check_env.py
""".replace('Path(BASE)', 'Path(' + repr(BASE) + ')').replace('PAYLOAD_SHA', repr(PAYLOAD_SHA))
    print(remote(client, 'set -e\n' + script, 'deploy_verify.json'), flush=True)


def launch(client):
    s = client.open_sftp()
    s.mkdir(BASE + '/rules')
    with s.open('/mnt/storage/STATUS.md', 'rb') as f:
        previous = f.read()
    for name, data in [('AGENTS.md', (EXP.parents[1] / 'AGENTS.md').read_bytes()), ('STATUS.md', previous)]:
        with s.open(BASE + '/rules/' + name, 'wx') as f:
            f.write(data)
    b = BASE + '/stage2'
    args = ['python', '-B', b+'/code/pts_server_batch.py', '--version', b+'/versions/pts_v001',
            '--parent-manifest', b+'/data/parent_runtime_manifest.json', '--protocol', b+'/data/pts_server_protocol_v002.json',
            '--input', PREVIOUS+'/research_foundation/input/native121', '--native-index', PREVIOUS+'/research_foundation/input/native121/native_index.json',
            '--development-ids', b+'/data/development_videos.json', '--protected-ids', b+'/data/protected_videos.json',
            '--engine-cache', PREVIOUS+'/run_native121/S1/trt_cache', '--server-root', BASE+'/rules', '--output', BASE+'/run_pts_abba', '--execute']
    launcher = 'set -e\nsource /mnt/storage/competition_setup/env.sh\ncd /mnt/storage\nexport PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1\nexec '+shlex.join(args)+'\n'
    with s.open(BASE+'/launch.sh','wx') as f:
        f.write(launcher.encode())
    cmd = 'set -e\ntest ! -e '+shlex.quote(BASE+'/launcher.pid')+'\ntest ! -e '+shlex.quote(BASE+'/run_pts_abba')+'\nnohup bash '+shlex.quote(BASE+'/launch.sh')+' >'+shlex.quote(BASE+'/launcher.log')+' 2>&1 </dev/null &\necho $!'
    pid = int(remote(client, cmd, 'launch_command.json').strip())
    with s.open(BASE+'/launcher.pid','wx') as f:
        f.write((str(pid)+'\n').encode())
    note=('2026-11-02 PTS AUTO2 engineering ABBA native121 running; four arms of 121/19778, fixed P1 algorithm, same engine, CPU decode + GPU model; no training or protected33/public15. PID '+str(pid)+'. '+BASE+'\n\n').encode()
    with s.open('/mnt/storage/STATUS.md','rb') as f:
        if f.read()!=previous:raise RuntimeError('Batch launched; shared STATUS changed, reconcile separately')
    with s.open('/mnt/storage/STATUS.md','wb') as f:f.write(note+previous)
    save('launch_receipt.json', {'pid':pid,'args':args,'server_base':BASE,'launched_utc':datetime.now(timezone.utc).isoformat()})
    print(json.dumps({'pid':pid,'server_base':BASE}),flush=True)


def poll(client):
    s=client.open_sftp();data={}
    for name, path in [('batch',BASE+'/run_pts_abba/batch_status.json')]:
        try:
            with s.open(path,'rb') as f:data[name]=json.loads(f.read())
        except FileNotFoundError:data[name]=None
    for arm in ('A1','B1','B2','A2'):
        try:
            with s.open(BASE+'/run_pts_abba/'+arm+'/console.log','rb') as f:
                data[arm]=f.read().decode('utf-8','replace')[-900:]
        except FileNotFoundError:pass
    with s.open(BASE+'/launcher.log','rb') as f:data['launcher_tail']=f.read().decode('utf-8','replace')[-1800:]
    save('poll_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'.json',data)
    batch=data.get('batch') or {}
    print(json.dumps({'status':batch.get('status'),'completed':batch.get('completed'),'model_runs':batch.get('model_runs'),'arms':[{k:v for k,v in a.items() if k not in ('probe','command')} for a in batch.get('arms',[])],'error':batch.get('error'),'tails':{k:v for k,v in data.items() if k!='batch'}},ensure_ascii=False),flush=True)


def collect(client):
    script = """source /mnt/storage/competition_setup/env.sh
python - <<'PY'
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,subprocess
b=Path(BASE);r=b/'run_pts_abba';v=b/'stage2/versions/pts_v001'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert (r/'exit_code.txt').exists() and (r/'evidence_receipt.json').exists(), 'batch not ready for collection'
status=json.loads((r/'batch_status.json').read_text())
manifest=json.loads((v/'runtime_manifest.json').read_text())
files=[{'path':x['path'],'bytes':(v/'participant'/x['path']).stat().st_size,'sha256':sha(v/'participant'/x['path'])} for x in manifest['files']]
engines=[]
for arm in ['A1','B1','B2','A2']:
 for p in sorted((r/arm/'trt_cache').rglob('*.engine')):
  engines.append({'arm':arm,'path':p.relative_to(r/arm/'trt_cache').as_posix(),'bytes':p.stat().st_size,'sha256':sha(p)})
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)
assert gpu.returncode==0
final={'checked_after_batch':True,'batch_status_sha256':sha(r/'batch_status.json'),'runtime_manifest_sha256':sha(v/'runtime_manifest.json'),'runtime_files':len(files),'files':files,'engines':engines,'actual_runtime_paths':sorted(p.relative_to(v/'participant').as_posix() for p in (v/'participant').rglob('*') if p.is_file()),'gpu_compute':gpu.stdout,'launcher_pidfile_mtime_utc':datetime.fromtimestamp((b/'launcher.pid').stat().st_mtime,timezone.utc).isoformat(),'finished_status_mtime_utc':datetime.fromtimestamp((r/'batch_status.json').stat().st_mtime,timezone.utc).isoformat(),'collected_utc':datetime.now(timezone.utc).isoformat()}
with (b/'final_assets.json').open('x') as f:json.dump(final,f,indent=2)
note=('2026-11-02 PTS AUTO2 ABBA batch ended: completed='+str(status.get('completed'))+', exit='+str(status.get('exit_code'))+', model runs='+str(status.get('model_runs'))+'. Evidence being downloaded; do not rerun. '+str(b)+'\\n\\n').encode()
p=Path('/mnt/storage/STATUS.md');p.write_bytes(note+p.read_bytes())
print(json.dumps({'completed':status.get('completed'),'exit_code':status.get('exit_code'),'evidence_sha256':sha(r/'evidence.zip'),'evidence_receipt_sha256':sha(r/'evidence_receipt.json'),'final_assets_sha256':sha(b/'final_assets.json'),'gpu_compute':gpu.stdout}))
PY
""".replace('Path(BASE)', 'Path('+repr(BASE)+')')
    result=json.loads(remote(client,script,'collect_command.json').strip().splitlines()[-1])
    s=client.open_sftp()
    for name, remote_path in [('evidence.zip', BASE+'/run_pts_abba/evidence.zip'),
                              ('evidence_receipt.json',BASE+'/run_pts_abba/evidence_receipt.json'),
                              ('final_assets.json',BASE+'/final_assets.json')]:
        target=LOCAL/name
        if target.exists():raise FileExistsError(name)
        s.get(remote_path,str(target))
        field={'evidence.zip':'evidence_sha256','evidence_receipt.json':'evidence_receipt_sha256','final_assets.json':'final_assets_sha256'}[name]
        if hashlib.sha256(target.read_bytes()).hexdigest()!=result[field]:raise ValueError('Download SHA mismatch')
    save('collection_receipt.json',result)
    print(json.dumps(result),flush=True)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('action',choices=('preflight','deploy','launch','poll','collect'));a=ap.parse_args()
    LOCAL.mkdir(parents=True,exist_ok=True)
    c=paramiko.SSHClient();c.load_system_host_keys(str(Path.home()/'.ssh/known_hosts'));c.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        c.connect('183.222.230.12',port=58340,username='root',password=os.environ.pop('MCLOUD_SSH_PASSWORD'),look_for_keys=False,allow_agent=False,timeout=25,auth_timeout=25)
        globals()[a.action](c)
    finally:c.close()


if __name__=='__main__':main()
