"""Bounded public15 transport; --check is entirely local and does not connect.

Connection actions require the user's current server availability confirmation.
Password stays in process memory, host keys use RejectPolicy, and every deploy,
run, collection and local extraction has a new-directory/no-overwrite boundary.
"""
import argparse
import ast
from datetime import datetime, timezone
import getpass
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shlex
import stat
import sys
import zipfile

from check_payload import CODE_FILES, require, sha, relative

EXP = Path(__file__).resolve().parents[1]
LOCAL = EXP/'runs/server_public15_v001'
BASE = '/mnt/storage/experiments/20261103_public15_baseline/server_batches/public15_v001'
ENGINE = '/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache'
ENGINE_REL = '8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine'
ENGINE_SHA = 'ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a'
ARCHIVE = EXP/'cache/public15_payload_v001.zip'
PAYLOAD_RECEIPT = EXP/'analysis/payload_receipt_v001.json'
ACTIONS = ('preflight', 'deploy', 'launch', 'poll', 'collect', 'record', 'close')


def stamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')


def save(name, value):
    LOCAL.mkdir(parents=True, exist_ok=True)
    with (LOCAL/name).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def payload():
    receipt = json.loads(PAYLOAD_RECEIPT.read_text(encoding='utf-8'))
    require(sha(ARCHIVE) == receipt['archive_sha256'] and ARCHIVE.stat().st_size == receipt['archive_bytes'],
            'Sealed local archive differs from receipt')
    require(receipt['contains_gt_event_file'] is False and receipt['public_videos'] == 15,
            'Payload scope differs')
    return receipt


def local_check():
    pending = []
    for name in CODE_FILES:
        path = EXP/'code'/name
        if not path.is_file():
            pending.append(str(path))
        elif path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
    protocol = EXP/'data/protocol_v001.json'
    if not protocol.exists():
        pending.append(str(protocol))
    else:
        json.loads(protocol.read_text(encoding='utf-8-sig'))
    receipt = payload() if ARCHIVE.exists() and PAYLOAD_RECEIPT.exists() else None
    print(json.dumps(dict(local_syntax_valid=True, pending_sources=pending,
                          sealed_payload=receipt is not None,
                          archive_sha256=None if receipt is None else receipt['archive_sha256'],
                          server_connections=0, writes=0), ensure_ascii=False))


def redact(text):
    return re.sub(r'(--(?:NotebookApp|ServerApp)\.token=)\S+', r'\1<redacted>', text)


def remote(client, script, label, timeout=300):
    _, stdout, stderr = client.exec_command('bash -lc ' + shlex.quote(script), timeout=timeout)
    out, err = redact(stdout.read().decode('utf-8', 'replace')), redact(stderr.read().decode('utf-8', 'replace'))
    code = stdout.channel.recv_exit_status()
    save(label + '_' + stamp() + '.json', dict(exit_code=code, stdout=out, stderr=err))
    if code:
        raise RuntimeError(f'{label}: exit {code}; {err[-2000:]}; {out[-1000:]}')
    return out


def python_remote(client, code, label):
    return remote(client, "source /mnt/storage/competition_setup/env.sh\ncd /mnt/storage\npython -B - <<'PUBLIC15_PY'\n"
                  + code + '\nPUBLIC15_PY\n', label)


def preflight(client):
    document_rows = []
    with client.open_sftp() as sftp:
        for name in ('AGENTS.md', 'STATUS.md'):
            try:
                with sftp.open('/mnt/storage/' + name, 'rb') as stream:
                    data = stream.read()
            except FileNotFoundError:
                document_rows.append(dict(path='/mnt/storage/' + name, exists=False,
                                          action='preserved absent; no restoration attempted'))
                continue
            target = LOCAL/('server_' + name.replace('.', '_') + '_' + stamp() + '.txt')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(data)
            document_rows.append(dict(path='/mnt/storage/' + name, exists=True,
                                      sha256=hashlib.sha256(data).hexdigest(), local_copy=str(target)))
    code = '''import hashlib,json,os,pathlib,shutil,subprocess,importlib.metadata
def run(args):
 p=subprocess.run(args,capture_output=True,text=True);return dict(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4194304),b''):h.update(block)
 return h.hexdigest()
processes=run(['ps','-eo','pid,ppid,etimes,comm,args'])
related=[]
for line in processes['stdout'].splitlines()[1:]:
 fields=line.split(None,4)
 if len(fields)==5 and fields[3].startswith(('python','torchrun')) and int(fields[0])!=os.getpid() and any(x in fields[4] for x in ['public15_server_batch.py','run.py','pose_probe.py','pts_server_batch.py']):related.append(line)
engine=pathlib.Path(ENGINE)/ENGINE_REL
versions={}
for name in ['torch','numpy','tensorrt','onnxruntime-gpu','av']:
 try:versions[name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:versions[name]=None
gpu=run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])
result=dict(git_status=run(['git','status','--short']),branch=run(['git','branch','--show-current']),head=run(['git','rev-parse','HEAD']),gpu_list=run(['nvidia-smi','-L']),gpu_compute=gpu,related_tasks=related,free_bytes=shutil.disk_usage('/mnt/storage').free,target_exists=pathlib.Path(BASE).exists(),engine_exists=engine.is_file(),engine_path=str(engine),engine_sha256=sha(engine) if engine.is_file() else None,versions=versions)
result['ready_for_new_deploy']=not result['target_exists'] and not related and gpu['exit_code']==0 and not gpu['stdout'].strip() and result['engine_sha256']==ENGINE_SHA
print(json.dumps(result))
'''
    code = (code.replace('pathlib.Path(BASE)', 'pathlib.Path(' + repr(BASE) + ')')
            .replace('pathlib.Path(ENGINE)', 'pathlib.Path(' + repr(ENGINE) + ')')
            .replace('ENGINE_REL', repr(ENGINE_REL)).replace('==ENGINE_SHA', '==' + repr(ENGINE_SHA)))
    result = json.loads(python_remote(client, code, 'preflight').strip().splitlines()[-1])
    result['server_documents'] = document_rows
    result['current_rules_snapshot'] = dict(local=str(EXP.parents[1]/'AGENTS.md'), global_restoration=False)
    save('preflight_receipt_' + stamp() + '.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def deploy(client):
    info = payload()
    python_remote(client, 'from pathlib import Path\np=Path(' + repr(BASE) + ');p.mkdir(parents=True,exist_ok=False)', 'deploy_new_directory')
    uploaded = [0]
    with client.open_sftp() as sftp, ARCHIVE.open('rb') as source, sftp.open(BASE+'/payload.zip.partial', 'wx') as destination:
        while True:
            block = source.read(1024*1024)
            if not block:
                break
            destination.write(block)
            uploaded[0] += len(block)
        destination.flush()
    code = '''from pathlib import Path,PurePosixPath
import hashlib,json,stat,zipfile,subprocess
b=Path(BASE);part=b/'payload.zip.partial';archive=b/'payload.zip'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4194304),b''):h.update(block)
 return h.hexdigest()
assert sha(part)==EXPECTED_SHA and not archive.exists()
part.rename(archive)
with zipfile.ZipFile(archive) as z:
 names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
 manifest=json.loads(z.read('PAYLOAD_MANIFEST.json'))
 rows={r['path']:r for r in manifest['files']};assert len(rows)==len(manifest['files'])
 assert set(names)==set(rows)|{'PAYLOAD_MANIFEST.json'}
 for name in names:
  path=PurePosixPath(name);info=z.getinfo(name);mode=stat.S_IFMT(info.external_attr>>16)
  assert not path.is_absolute() and '..' not in path.parts and ':' not in name and '\\\\' not in name
  assert path.as_posix()==name and mode in (0,stat.S_IFREG)
  target=b/name;assert target.resolve().is_relative_to(b.resolve()) and not target.exists()
  data=z.read(name)
  if name in rows:assert len(data)==rows[name]['bytes'] and hashlib.sha256(data).hexdigest()==rows[name]['sha256']
  target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as f:f.write(data)
subprocess.run(['python','-B',str(b/'code/check_payload.py'),str(b)],check=True)
print(json.dumps(dict(archive_sha256=EXPECTED_SHA,files=len(names),base=str(b),contains_gt_event_file=False)))
'''
    code = code.replace('Path(BASE)', 'Path(' + repr(BASE) + ')').replace('EXPECTED_SHA', repr(info['archive_sha256']))
    result = json.loads(python_remote(client, code, 'deploy_verify').strip().splitlines()[-1])
    save('deployment_receipt.json', result)
    print(json.dumps(result), flush=True)


def launch(client):
    info = payload()
    # The launcher also repeats the full payload/integrity/environment checks.
    script = ('set -euo pipefail\nBASE=' + shlex.quote(BASE) + '\n'
              + 'test ! -e "$BASE/runs"\n'
              + 'test "$(sha256sum "$BASE/payload.zip" | cut -d\' \' -f1)" = ' + shlex.quote(info['archive_sha256']) + '\n'
              + 'mkdir "$BASE/runs"\n'
              + 'nohup bash "$BASE/code/launch_batch.sh" "$BASE" > "$BASE/runs/launcher_v001.log" 2>&1 < /dev/null &\n'
              + 'pid=$!\nprintf "%s\\n" "$pid" > "$BASE/runs/launcher_v001.pid"\nprintf "%s\\n" "$pid"\n')
    pid = int(remote(client, script, 'launch_command').strip().splitlines()[-1])
    save('launch_receipt.json', dict(pid=pid, base=BASE, launched_utc=datetime.now(timezone.utc).isoformat(),
                                   launcher='code/launch_batch.sh', per_arm_timeout_seconds=300, outer_timeout_seconds=1500))
    print(json.dumps(dict(pid=pid, base=BASE, launched=True)), flush=True)


def poll(client):
    code = '''from pathlib import Path
import json,subprocess
b=Path(BASE);out={}
for name in ['runs/launcher_v001.log','runs/public15_v001.preflight/exit_code.txt','runs/public15_v001/batch_receipt.json','runs/public15_v001/S0/arm_receipt.json','runs/public15_v001/S1/arm_receipt.json','runs/public15_v001/checks/decode_preflight.log']:
 p=b/name
 if p.is_file():
  text=p.read_text(errors='replace')
  try:out[name]=json.loads(text) if name.endswith('.json') else text[-1000:]
  except json.JSONDecodeError:out[name]={'being_written_or_invalid':True,'bytes':len(text)}
p=b/'runs/public15_v001/decode_preflight/decode_gate.json'
if p.is_file():
 try:
  gate=json.loads(p.read_text());out['decode_progress']={k:v for k,v in gate.items() if k not in ['cpu_auto2_rows','gpu_rows']}
  for key in ['cpu_auto2_rows','gpu_rows']:out['decode_progress'][key]={'count':len(gate.get(key,[])),'last':gate.get(key,[])[-1] if gate.get(key) else None}
 except json.JSONDecodeError:out['decode_progress']={'being_written_or_invalid':True}
p=b/'runs/launcher_v001.pid'
if p.exists():out['launcher_process']=subprocess.run(['ps','-p',p.read_text().strip(),'-o','pid,etimes,stat,args'],capture_output=True,text=True).stdout
out['gpu_compute']=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True).stdout
print(json.dumps(out))
'''.replace('Path(BASE)', 'Path(' + repr(BASE) + ')')
    print(python_remote(client, code, 'poll'), flush=True)


def extract_evidence(archive_path, receipt_path, destination):
    require(not destination.exists(), 'Preserve existing local extraction')
    receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
    rows = {row['path']: row for row in receipt['files']}
    require(len(rows) == len(receipt['files']), 'Duplicate collected file identity')
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        require(len(names) == len(set(names)) and set(names) == set(rows)|{'evidence_receipt.json'}
                and archive.testzip() is None, 'Collected ZIP inventory/CRC failure')
        for name in names:
            relative(name)
            mode = stat.S_IFMT(archive.getinfo(name).external_attr >> 16)
            require(mode in (0, stat.S_IFREG), 'Collected ZIP contains a special file')
            data = archive.read(name)
            if name == 'evidence_receipt.json':
                require(data == receipt_path.read_bytes(), 'Embedded evidence receipt differs')
            else:
                require(len(data) == rows[name]['bytes'] and hashlib.sha256(data).hexdigest() == rows[name]['sha256'],
                        'Collected member SHA mismatch')
        destination.mkdir(parents=True, exist_ok=False)
        for name in names:
            target = destination/name
            require(target.resolve().is_relative_to(destination.resolve()), 'Collected path escapes destination')
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(archive.read(name))


def collect(client):
    # Success is not required: preflight/arm/timeout failures retain their evidence.
    code = '''from pathlib import Path
import json,hashlib,zipfile,subprocess
b=Path(BASE);r=b/'runs';outer=r/'public15_v001.preflight/exit_code.txt'
assert outer.is_file(),'Launcher has not recorded completion; do not snapshot a live run'
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(4194304),b''):h.update(block)
 return h.hexdigest()
receipt=b/'evidence_receipt.json';archive=b/'evidence.zip'
if not receipt.exists() and not archive.exists():
 payload=json.loads((b/'PAYLOAD_MANIFEST.json').read_text());mismatches=[]
 for row in payload['files']:
  p=b/row['path']
  if not p.is_file() or p.stat().st_size!=row['bytes'] or sha(p)!=row['sha256']:mismatches.append(row['path'])
 rows=[];engines=[];omitted=[]
 for p in sorted(r.rglob('*')):
  if not p.is_file():continue
  item=dict(path=p.relative_to(b).as_posix(),bytes=p.stat().st_size,sha256=sha(p))
  if p.suffix=='.engine':engines.append(item)
  elif p.suffix in ('.json','.jsonl','.log','.txt','.pid','.md','.csv') and p.stat().st_size<=20971520:rows.append(item)
  else:omitted.append(dict(item,reason='Non-evidence extension or file above explicit20MiB per-file cap; preserved on server'))
 gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)
 status=r/'public15_v001/batch_receipt.json'
 result=dict(files=rows,engine_files_hash_only=engines,omitted_preserved_files=omitted,payload_assets_unchanged=not mismatches,payload_mismatches=mismatches,outer_exit=outer.read_text().strip(),batch_receipt=json.loads(status.read_text()) if status.is_file() else None,gpu_compute=gpu.stdout,gpu_query_exit=gpu.returncode,collection_does_not_imply_success=True)
 with receipt.open('x') as f:json.dump(result,f,indent=2);f.write('\\n')
 with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
  for row in rows:z.write(b/row['path'],row['path'])
  z.write(receipt,'evidence_receipt.json')
assert receipt.is_file() and archive.is_file(),'Partial evidence artifact preserved; inspect instead of overwriting'
result=json.loads(receipt.read_text())
print(json.dumps(dict(evidence_sha256=sha(archive),receipt_sha256=sha(receipt),files=len(result['files']),outer_exit=result['outer_exit'],gpu_compute=result['gpu_compute'],collection_does_not_imply_success=True)))
'''.replace('Path(BASE)', 'Path(' + repr(BASE) + ')')
    result = json.loads(python_remote(client, code, 'collect_command').strip().splitlines()[-1])
    with client.open_sftp() as sftp:
        for name, key in (('evidence.zip', 'evidence_sha256'), ('evidence_receipt.json', 'receipt_sha256')):
            target = LOCAL/name
            part = LOCAL/(name + '.partial')
            require(not target.exists() and not part.exists(), 'Existing collection/partial download must be preserved')
            with part.open('xb') as destination, sftp.open(BASE+'/'+name, 'rb') as source:
                while True:
                    block = source.read(1024*1024)
                    if not block:
                        break
                    destination.write(block)
            require(sha(part) == result[key], 'Downloaded evidence SHA mismatch')
            part.rename(target)
    extract_evidence(LOCAL/'evidence.zip', LOCAL/'evidence_receipt.json', LOCAL/'extracted')
    result.update(local_crc_member_hashes_verified=True, local_extraction=str(LOCAL/'extracted'))
    save('collection_receipt.json', result)
    print(json.dumps(result), flush=True)


def record(client):
    """Record verified completion/failure, then prepend without replacing history."""
    collected = json.loads((LOCAL/'collection_receipt.json').read_text(encoding='utf-8'))
    require(collected.get('local_crc_member_hashes_verified') is True, 'Verified local collection required before recording')
    require(sha(LOCAL/'evidence_receipt.json') == collected['receipt_sha256']
            and sha(LOCAL/'evidence.zip') == collected['evidence_sha256'], 'Local collected evidence changed')
    with client.open_sftp() as sftp, sftp.open('/mnt/storage/STATUS.md', 'rb') as stream:
        old_status = stream.read()
    with (LOCAL/('server_STATUS_before_record_' + stamp() + '.md')).open('xb') as stream:
        stream.write(old_status)
    code = '''from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os
b=Path(BASE);status_path=Path('/mnt/storage/STATUS.md');record_path=b.parents[1]/'实验记录.md'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(4194304),b''):h.update(chunk)
 return h.hexdigest()
assert sha(b/'evidence.zip')==EVIDENCE_SHA and sha(b/'evidence_receipt.json')==RECEIPT_SHA
evidence=json.loads((b/'evidence_receipt.json').read_text());outer=(b/'runs/public15_v001.preflight/exit_code.txt').read_text().strip()
batch_path=b/'runs/public15_v001/batch_receipt.json';batch=json.loads(batch_path.read_text()) if batch_path.is_file() else None
assert outer==evidence['outer_exit'] and batch==evidence['batch_receipt'],'Terminal state changed after collection'
ok=outer=='0' and batch is not None and batch.get('completed') is True and evidence['payload_assets_unchanged'] is True
state='完整推理已完成，本地评分待做' if ok else '失败或未完整完成；保留证据，不重跑或声称通过'
now=datetime.now(timezone.utc).isoformat();count=0 if batch is None else batch.get('model_runs_started',0)
text='# 官方公开15双臂完整对照：服务器执行记录\\n\\n核验UTC：'+now+'\\n\\n状态：'+state+'。\\n\\n运行目录：`'+str(b/'runs/public15_v001')+'`。外层退出码：`'+outer+'`；实际启动模型运行次数：`'+str(count)+'`。两臂为纯官方 `participant.solution:Solution` 与当前 `participant.p1_pts_parallel:Solution`。\\n\\n证据：`'+str(b/'evidence.zip')+'`，SHA256 `'+EVIDENCE_SHA+'`；证据收据 SHA256 `'+RECEIPT_SHA+'`。本地已回读ZIP CRC及逐成员SHA。\\n\\n本批不改变默认入口或当前基线；未训练，GT留在本地，评分尚未进行。公开15属于已曝光开发参考，不能称独立测试。完整本地评分和Git记录随后补充，未完成项目不写成已完成。\\n'
old=status_path.read_bytes();assert hashlib.sha256(old).hexdigest()==STATUS_SHA,'Server STATUS changed; preserve concurrent edit'
assert not record_path.exists(),'Existing experiment record must not be overwritten'
with record_path.open('x',encoding='utf-8') as f:f.write(text)
prefix=('2026-11-03 public15 S0/S1：'+state+'；证据 '+str(b/'evidence.zip')+'。不改变基线，本地评分待做。\\n\\n').encode('utf-8')
assert status_path.read_bytes()==old,'Server STATUS changed before prepend; preserve it'
temporary=status_path.with_name('STATUS.public15_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')+'.tmp')
with temporary.open('xb') as f:f.write(prefix+old)
assert status_path.read_bytes()==old,'Server STATUS changed before replacement; preserve temp and current file'
os.replace(temporary,status_path)
assert status_path.read_bytes()==prefix+old
receipt=dict(record_path=str(record_path),record_sha256=sha(record_path),status_before_sha256=STATUS_SHA,status_after_sha256=sha(status_path),status_prepend_only=True,baseline_changed=False,scoring_performed=False,complete_inference_verified=ok,outer_exit=outer,created_utc=now)
with (b/'server_record_receipt.json').open('x') as f:json.dump(receipt,f,indent=2)
print(json.dumps(receipt))
'''
    code = (code.replace('Path(BASE)', 'Path(' + repr(BASE) + ')')
            .replace('EVIDENCE_SHA', repr(collected['evidence_sha256']))
            .replace('RECEIPT_SHA', repr(collected['receipt_sha256']))
            .replace('STATUS_SHA', repr(hashlib.sha256(old_status).hexdigest())))
    result = json.loads(python_remote(client, code, 'record_terminal_state').strip().splitlines()[-1])
    save('server_record_receipt.json', result)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def close(client):
    result = remote(client, "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader\n", 'close_gpu')
    save('session_close_' + stamp() + '.json', dict(gpu_compute=result, gpu_empty=not result.strip(),
            ssh_session_will_close=True, instance_power_control_performed=False, timestamp_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(gpu_compute=result, ssh_session_will_close=True, instance_power_control_performed=False)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', nargs='?', choices=ACTIONS)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if args.check:
        require(args.action is None, '--check cannot perform a server action')
        local_check()
        return
    sys.path.insert(0, str(Path.home()/'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko
    password = getpass.getpass('SSH password (not logged): ')
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home()/'.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect('183.222.230.12', port=58340, username='root', password=password,
                       look_for_keys=False, allow_agent=False, timeout=25, auth_timeout=25)
        password = None
        if args.action:
            globals()[args.action](client)
        else:
            print('CONNECTED. Bounded actions: preflight deploy launch poll collect record close quit', flush=True)
            for line in sys.stdin:
                action = line.strip()
                if action == 'quit':
                    break
                try:
                    require(action in ACTIONS, 'Unknown bounded action')
                    globals()[action](client)
                except Exception as error:
                    print(json.dumps(dict(action=action, error_type=type(error).__name__, error=str(error))), flush=True)
                if action == 'close':
                    break
                print('READY', flush=True)
    finally:
        password = None
        client.close()


if __name__ == '__main__':
    main()
