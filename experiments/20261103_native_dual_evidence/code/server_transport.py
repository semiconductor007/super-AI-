"""One interactive SSH session for the sealed native10 smoke; --check is local.

Passwords live only in memory. Known host keys are mandatory; no instance power
control, package installation, shared file restoration or shared STATUS rewrite.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import getpass
import hashlib
import io
import json
from pathlib import Path
import shlex
import sys
import time
import zipfile
import contextlib

from build_evidence_plan import EXP, require, sha, save, relative
from package_evidence import ARCHIVE, RECEIPT, CODE_FILES

BASE = "/mnt/storage/experiments/20261103_native_dual_evidence/server_batches/smoke_v001"
LOCAL = EXP / "runs/server_smoke_v001"
ACTIONS = ("preflight", "deploy", "resume", "launch", "poll", "collect", "record", "close")


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def journal(name, doc):
    LOCAL.mkdir(parents=True, exist_ok=True)
    target = LOCAL / (name + "_" + stamp() + ".json")
    with target.open("x", encoding="utf-8") as stream:
        json.dump(doc, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return target


def payload():
    r = json.loads(RECEIPT.read_text(encoding="utf-8"))
    require(sha(ARCHIVE) == r["archive_sha256"] and ARCHIVE.stat().st_size == r["archive_bytes"], "Sealed local package differs")
    require(r["contains_GT_or_labels"] is False and r["fresh_plan_only_exit_code"] == 0, "Payload not ready")
    return r


def local_check():
    for name in CODE_FILES:
        ast.parse((EXP / "code" / name).read_text(encoding="utf-8"), filename=name)
    r = payload() if RECEIPT.exists() and ARCHIVE.exists() else None
    templates = template_check()
    print(json.dumps({"local_syntax_valid": True, "sealed_payload_available": r is not None,
        "archive_sha256": None if r is None else r["archive_sha256"], "server_connections": 0,
        "password_method": "getpass in memory only", "host_key_policy": "RejectPolicy", "pipelined_sftp": True,
        "generated_template_checks": templates}))


def template_check():
    """Exercise every action's code generation with in-memory fake I/O only."""
    data = b"synthetic local transport contract"
    class Captured(Exception):
        pass
    class Buffer(io.BytesIO):
        def set_pipelined(self, enabled):
            require(enabled is True, "Pipelined SFTP must be explicit")
    class FakeArchive:
        def open(self, mode):
            return io.BytesIO(data)
    class FakeSFTP:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def open(self, *args): return Buffer()
        def get_channel(self): return self
        def settimeout(self, seconds): require(seconds == 120, "Finite SFTP timeout required")
    class FakeClient:
        def open_sftp(self): return FakeSFTP()
    checked = []
    def capture(client, code, name, timeout=180):
        parsed = ast.parse(code, filename=name)
        checked.append(name)
        for node in ast.walk(parsed):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value.startswith("#!/usr/bin/env bash"):
                timing = node.value.split("<<'TIMING_PY'\n", 1)[1].split("\nTIMING_PY", 1)[0]
                ast.parse(timing, filename="launch_TIMING_PY")
                checked.append("launch_TIMING_PY")
        if name == "upload_prepare":
            return {"offset": 0, "prefix_sha256": hashlib.sha256(b"").hexdigest()}
        raise Captured
    replacements = {"remote": capture, "ARCHIVE": FakeArchive(),
                    "payload": lambda: {"archive_sha256": hashlib.sha256(data).hexdigest(), "archive_bytes": len(data)},
                    "read_server_rules": lambda client: []}
    originals = {key: globals()[key] for key in replacements}
    try:
        globals().update(replacements)
        with contextlib.redirect_stdout(io.StringIO()):
            for action in ACTIONS:
                try:
                    globals()[action](FakeClient())
                except Captured:
                    pass
    finally:
        globals().update(originals)
    return {"actions": list(ACTIONS), "parsed_templates": checked, "network_calls": 0, "password_reads": 0}


def remote(client, code, name, timeout=180):
    script = "source /mnt/storage/competition_setup/env.sh\ncd /mnt/storage\npython -B - <<'NATIVE_EVIDENCE_PY'\n" + code + "\nNATIVE_EVIDENCE_PY\n"
    _, stdout, stderr = client.exec_command("bash -lc " + shlex.quote(script), timeout=timeout)
    output = stdout.read().decode("utf-8", "replace")
    error = stderr.read().decode("utf-8", "replace")
    rc = stdout.channel.recv_exit_status()
    journal(name, {"exit_code": rc, "stdout": output, "stderr": error})
    require(rc == 0, f"{name} failed, exit {rc}: {error[-1200:]} {output[-1200:]}")
    return json.loads(output.strip().splitlines()[-1])


def read_server_rules(client):
    """Keep AGENTS and only the current STATUS prefix for root's bounded review."""
    rows = []
    LOCAL.mkdir(parents=True, exist_ok=True)
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(120)
        for name in ("AGENTS.md", "STATUS.md"):
            try:
                with sftp.open("/mnt/storage/" + name, "rb") as stream:
                    if name == "STATUS.md":
                        lines = []
                        for _ in range(8):
                            line = stream.readline()
                            if not line:
                                break
                            lines.append(line)
                        data = b"".join(lines)
                    else:
                        data = stream.read()
            except FileNotFoundError:
                rows.append({"path": "/mnt/storage/" + name, "exists": False, "restored": False})
                continue
            dest = LOCAL / ("server_" + name.replace(".", "_") + "_" + stamp() + ".txt")
            with dest.open("xb") as f:
                f.write(data)
            rows.append({"path": "/mnt/storage/" + name, "exists": True, "local_copy": str(dest),
                         "copied_sha256": hashlib.sha256(data).hexdigest(),
                         "copy_scope": "first8lines_only_no_full_history_display" if name == "STATUS.md" else "full_rules", "restored": False})
    return rows


def preflight(client):
    document_copies = read_server_rules(client)
    code = r'''from pathlib import Path
import json,hashlib,subprocess,os,shutil,importlib.metadata
def run(cmd):
 p=subprocess.run(cmd,capture_output=True,text=True);return dict(exit_code=p.returncode,stdout=p.stdout,stderr=p.stderr)
documents=[]
for n in ('AGENTS.md','STATUS.md'):
 p=Path('/mnt/storage')/n
 documents.append(dict(path=str(p),exists=p.is_file(),sha256=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None,restored=False))
gpu=run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])
ps=run(['ps','-eo','pid,ppid,comm']);process_rows=[]
for line in ps['stdout'].splitlines()[1:]:
 fields=line.split(None,2)
 if len(fields)==3:process_rows.append((int(fields[0]),int(fields[1]),fields[2]))
parents={pid:ppid for pid,ppid,comm in process_rows};excluded=set();current=os.getpid()
while current and current not in excluded:excluded.add(current);current=parents.get(current,0)
scripts={'server_evidence_batch.py','pose_probe.py','pts_server_batch.py','public15_server_batch.py'};related=[]
for pid,ppid,comm in process_rows:
 if pid in excluded:continue
 try:arguments=(Path('/proc')/str(pid)/'cmdline').read_bytes().decode('utf-8','replace').split('\x00')
 except (OSError,ProcessLookupError):continue
 matches=sorted({Path(arg).name for arg in arguments if Path(arg).name in scripts})
 if matches:related.append(dict(pid=pid,ppid=ppid,comm=comm,matched_script_names=matches))
versions={}
for n in ('torch','torchvision','numpy','av','opencv-python'):
 try:versions[n]=importlib.metadata.version(n)
 except importlib.metadata.PackageNotFoundError:versions[n]=None
print(json.dumps(dict(documents=documents,git_status=run(['git','status','--short']),git_head=run(['git','rev-parse','HEAD']),branch=run(['git','branch','--show-current']),gpu=gpu,gpu_list=run(['nvidia-smi','-L']),related=related,versions=versions,free_bytes=shutil.disk_usage('/mnt/storage').free,base_exists=Path(BASE).exists(),ready_for_smoke=not gpu['stdout'].strip() and gpu['exit_code']==0 and not related,shared_dirty_state_preserved=True)))
'''.replace("Path(BASE)", "Path(" + repr(BASE) + ")")
    result = remote(client, code, "preflight")
    result["rule_document_copies"] = document_copies
    journal("preflight_rule_copies", document_copies)
    print(json.dumps(result, ensure_ascii=False), flush=True)


def prefix_hash(path, length):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        remaining = length
        while remaining:
            block = stream.read(min(1024 * 1024, remaining))
            require(bool(block), "Local partial prefix exceeds archive")
            h.update(block)
            remaining -= len(block)
    return h.hexdigest()


def upload(client, resume=False):
    info = payload()
    identity = {"archive_sha256": info["archive_sha256"], "archive_bytes": info["archive_bytes"]}
    code = '''from pathlib import Path
import json,hashlib
b=Path(BASE);identity=__UPLOAD_SPEC__
if RESUME:
 assert b.is_dir() and json.loads((b/'UPLOAD_IDENTITY.json').read_text())==identity
 assert not (b/'payload.zip').exists() and not (b/'PAYLOAD_MANIFEST.json').exists()
else:
 b.mkdir(parents=True,exist_ok=False)
 (b/'UPLOAD_IDENTITY.json').write_text(json.dumps(identity))
p=b/'payload.zip.partial';n=p.stat().st_size if p.exists() else 0
assert n<=identity['archive_bytes']
h=hashlib.sha256()
if p.exists():
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
print(json.dumps(dict(offset=n,prefix_sha256=h.hexdigest())))
'''.replace("Path(BASE)", "Path(" + repr(BASE) + ")").replace("__UPLOAD_SPEC__", repr(identity)).replace("RESUME", repr(resume))
    state = remote(client, code, "upload_prepare")
    require(prefix_hash(ARCHIVE, state["offset"]) == state["prefix_sha256"], "Partial remote prefix differs; preserve failure")
    started, last_report = time.perf_counter(), time.perf_counter()
    sent, total = state["offset"], info["archive_bytes"]
    print(json.dumps({"upload_start_bytes": sent, "total_bytes": total, "resume": resume, "pipelined": True}), flush=True)
    with client.open_sftp() as sftp, ARCHIVE.open("rb") as source:
        sftp.get_channel().settimeout(120)
        mode = "r+b" if state["offset"] else "wb"
        with sftp.open(BASE + "/payload.zip.partial", mode) as target:
            target.set_pipelined(True)
            target.seek(sent)
            source.seek(sent)
            while True:
                block = source.read(1024 * 1024)
                if not block:
                    break
                target.write(block)
                sent += len(block)
                if time.perf_counter() - last_report >= 3 or sent == total:
                    print(json.dumps({"upload_bytes_submitted": sent, "total_bytes": total,
                        "percent": round(sent * 100 / total, 1), "elapsed_seconds": round(time.perf_counter() - started, 1)}), flush=True)
                    last_report = time.perf_counter()
            target.flush()  # close also waits for pipelined acknowledgements.
    code = r'''from pathlib import Path,PurePosixPath
import hashlib,json,stat,zipfile,subprocess
b=Path(BASE);p=b/'payload.zip.partial'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
assert p.stat().st_size==BYTES and sha(p)==DIGEST
p.rename(b/'payload.zip')
with zipfile.ZipFile(b/'payload.zip') as z:
 names=z.namelist();assert len(names)==len(set(names)) and z.testzip() is None
 doc=json.loads(z.read('PAYLOAD_MANIFEST.json'));rows={r['path']:r for r in doc['files']}
 assert len(rows)==len(doc['files']) and set(names)==set(rows)|{'PAYLOAD_MANIFEST.json'}
 for name in names:
  rel=PurePosixPath(name);assert not rel.is_absolute() and '..' not in rel.parts and ':' not in name and chr(92) not in name
  assert str(rel)==name and stat.S_IFMT(z.getinfo(name).external_attr>>16) in (0,stat.S_IFREG)
  blob=z.read(name)
  if name in rows:assert len(blob)==rows[name]['bytes'] and hashlib.sha256(blob).hexdigest()==rows[name]['sha256']
  target=b/name;assert target.resolve().is_relative_to(b.resolve()) and not target.exists()
  target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as f:f.write(blob)
check=subprocess.run(['python','-B',str(b/'code/package_evidence.py'),'--check-bundle',str(b)],capture_output=True,text=True)
assert check.returncode==0,(check.stdout,check.stderr)
print(json.dumps(dict(deployed=True,archive_sha256=DIGEST,members=len(names),check_stdout=check.stdout)))
'''.replace("Path(BASE)", "Path(" + repr(BASE) + ")").replace("BYTES", str(total)).replace("DIGEST", repr(info["archive_sha256"]))
    print(json.dumps(remote(client, code, "deploy_verify", timeout=300)), flush=True)


def deploy(client):
    upload(client, False)


def resume(client):
    upload(client, True)


def launch(client):
    info = payload()
    script = '''#!/usr/bin/env bash
set -u
source /mnt/storage/competition_setup/env.sh
cd BASE
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
start=$(date +%s%N)
timeout --signal=TERM --kill-after=30s 1200s python -u -B code/server_evidence_batch.py --bundle-root BASE --output BASE/runs/smoke_v001 --execute
rc=$?
finish=$(date +%s%N)
printf '%s\\n' "$rc" > BASE/runs/launcher_exit_code.txt
python -B - "$start" "$finish" "$rc" <<'TIMING_PY'
import json,sys
from pathlib import Path
Path('runs/launcher_timing.json').write_text(json.dumps(dict(process_wall_seconds=(int(sys.argv[2])-int(sys.argv[1]))/1e9,exit_code=int(sys.argv[3]),scope='external timeout+Python full process wall; includes environment imports, prechecks, decode, models and cleanup'))+'\\n')
TIMING_PY
exit "$rc"
'''.replace("BASE", shlex.quote(BASE))
    code = '''from pathlib import Path
import json,hashlib,subprocess
b=Path(BASE)
assert hashlib.sha256((b/'payload.zip').read_bytes()).hexdigest()==DIGEST
assert not (b/'runs').exists()
(b/'runs').mkdir()
p=b/'launch_smoke.sh';p.write_text(SCRIPT)
with (b/'runs/launcher.log').open('wb') as log:
 proc=subprocess.Popen(['bash',str(p)],stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(b/'runs/launcher.pid').write_text(str(proc.pid))
print(json.dumps(dict(pid=proc.pid,launcher_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),outer_timeout_seconds=1200,kill_grace_seconds=30)))
'''.replace("Path(BASE)", "Path(" + repr(BASE) + ")").replace("DIGEST", repr(info["archive_sha256"])).replace("SCRIPT", repr(script))
    print(json.dumps(remote(client, code, "launch")), flush=True)


def poll(client):
    code = '''from pathlib import Path
import json,subprocess
b=Path(BASE);out={}
for name in ('runs/smoke_v001/batch_status.json','runs/launcher_exit_code.txt','runs/launcher_timing.json'):
 p=b/name
 if p.exists():
  try:
   d=json.loads(p.read_text())
   if isinstance(d,dict) and 'videos' in d:
    d['videos']=[{k:v for k,v in row.items() if k in ('video_id','status','candidates','window_statuses','unknown_reasons','wall_seconds','error')} for row in d['videos']]
   out[name]=d
  except json.JSONDecodeError:out[name]='being written'
p=b/'runs/launcher.log'
if p.exists():out['log_tail']=p.read_text(errors='replace')[-1800:]
for name in ('runs/launcher.pid','runs/smoke_v001/batch.pid'):
 p=b/name
 if p.exists():out[name]=subprocess.run(['ps','-p',p.read_text().strip(),'-o','pid,ppid,etimes,stat,args'],capture_output=True,text=True).stdout
out['gpu']=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True).stdout
print(json.dumps(out))
'''.replace("Path(BASE)", "Path(" + repr(BASE) + ")")
    print(json.dumps(remote(client, code, "poll"), ensure_ascii=False), flush=True)


def collect(client):
    token = stamp()
    code = '''from pathlib import Path
import json,hashlib,subprocess,zipfile
b=Path(BASE);checks=[]
for name in ('runs/launcher.pid','runs/smoke_v001/batch.pid'):
 p=b/name
 if p.exists():
  pid=p.read_text().strip();result=subprocess.run(['ps','-p',pid,'-o','stat='],capture_output=True,text=True)
  alive=result.returncode==0 and not result.stdout.strip().startswith('Z')
  checks.append(dict(pid=pid,alive=alive,state=result.stdout.strip()))
  assert not alive,'Own process still active; use poll, do not collect mutable outputs'
assert (b/'runs/launcher_exit_code.txt').exists(),'Actual launcher exit receipt is not yet available'
files=sorted(p for p in (b/'runs').rglob('*') if p.is_file());rows=[]
for p in files:rows.append(dict(path=p.relative_to(b).as_posix(),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
archive=b/('evidence_'+TOKEN+'.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
 for p in files:z.write(p,p.relative_to(b).as_posix())
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)
doc=dict(files=rows,archive=archive.name,archive_bytes=archive.stat().st_size,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),own_process_checks=checks,launcher_exit_code=int((b/'runs/launcher_exit_code.txt').read_text()),gpu_after=dict(exit_code=gpu.returncode,stdout=gpu.stdout,stderr=gpu.stderr),failed_outputs_preserved=True)
receipt=b/('collection_'+TOKEN+'.json');receipt.write_text(json.dumps(doc,indent=2)+'\\n')
print(json.dumps(dict(receipt=receipt.name,receipt_sha256=hashlib.sha256(receipt.read_bytes()).hexdigest(),**doc)))
'''.replace("Path(BASE)", "Path(" + repr(BASE) + ")").replace("TOKEN", repr(token))
    info = remote(client, code, "collect_freeze")
    dest = LOCAL / ("collection_" + token)
    dest.mkdir(parents=True, exist_ok=False)
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(120)
        for name in (info["receipt"], info["archive"]):
            sftp.get(BASE + "/" + name, str(dest / name))
    require(sha(dest / info["receipt"]) == info["receipt_sha256"] and sha(dest / info["archive"]) == info["archive_sha256"], "Downloaded collection identity differs")
    require((dest / info["archive"]).stat().st_size == info["archive_bytes"], "Downloaded archive size differs")
    rows = {r["path"]: r for r in info["files"]}
    with zipfile.ZipFile(dest / info["archive"]) as z:
        require(z.testzip() is None and len(z.namelist()) == len(rows) and set(z.namelist()) == set(rows), "Evidence inventory/CRC mismatch")
        for name in z.namelist():
            relative(name)
            require(name.startswith("runs/"), "Collected file outside independent run")
            data = z.read(name)
            require(len(data) == rows[name]["bytes"] and hashlib.sha256(data).hexdigest() == rows[name]["sha256"], "Evidence member SHA/size differs")
            p = dest / "extracted" / name
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as stream:
                stream.write(data)
    journal("collection_verified", {"local_path": str(dest), "files": len(rows), "archive_sha256": info["archive_sha256"],
        "actual_launcher_exit_code": info["launcher_exit_code"], "gpu_after": info["gpu_after"], "own_process_checks": info["own_process_checks"]})
    print(json.dumps({"collection": str(dest), "member_hashes_verified": True, "launcher_exit_code": info["launcher_exit_code"], "gpu_after": info["gpu_after"]}), flush=True)


def record(client):
    code = '''from pathlib import Path
import json,hashlib
b=Path(BASE);p=b/'server_record.md'
assert not p.exists() and (b/'runs/launcher_exit_code.txt').exists()
rc=(b/'runs/launcher_exit_code.txt').read_text().strip()
text='# Native-time evidence smoke\\n\\nFixed10 videos/3080frames/143 candidate maximum. Evidence only; no training, labels, scoring or event output. Actual outer exit: '+rc+'. See runs/smoke_v001/batch_status.json and per-video evidence. Unknown and failed records retained. No full121 expansion. Shared STATUS and dirty files unchanged.\\n'
with p.open('x') as f:f.write(text)
print(json.dumps(dict(record=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),shared_STATUS_modified=False)))
'''.replace("Path(BASE)", "Path(" + repr(BASE) + ")")
    print(json.dumps(remote(client, code, "record")), flush=True)


def close(client):
    code = "import json,subprocess\np=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)\nprint(json.dumps(dict(gpu_compute=p.stdout,gpu_query_exit=p.returncode,ssh_session_closing=True,instance_power_control=False)))"
    print(json.dumps(remote(client, code, "close_occupancy")), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", nargs="?", choices=ACTIONS)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--host", default="183.222.230.12")
    ap.add_argument("--port", type=int, default=58340)
    ap.add_argument("--user", default="root")
    ap.add_argument("--known-hosts", type=Path, default=Path.home() / ".ssh/known_hosts")
    a = ap.parse_args()
    if a.check:
        require(a.action is None, "--check never connects")
        local_check()
        return
    payload()
    require(a.known_hosts.is_file(), "Existing known_hosts is required; no automatic host trust")
    sys.path.insert(0, str(Path.home() / "AppData/Local/Temp/codex-github-ssh-20261002"))
    import paramiko
    password = getpass.getpass("SSH password (memory only, not logged): ")
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(a.known_hosts))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    try:
        client.connect(a.host, port=a.port, username=a.user, password=password, allow_agent=False,
                       look_for_keys=False, timeout=25, auth_timeout=25)
        client.get_transport().set_keepalive(30)
        password = None
        if a.action:
            globals()[a.action](client)
        else:
            print("CONNECTED. Actions: preflight deploy resume launch poll collect record close quit", flush=True)
            for line in sys.stdin:
                action = line.strip()
                if action == "quit":
                    break
                try:
                    require(action in ACTIONS, "Unknown bounded action")
                    globals()[action](client)
                except Exception as error:
                    print(json.dumps({"action": action, "error_type": type(error).__name__, "error": str(error)}), flush=True)
                if action == "close":
                    break
                print("READY", flush=True)
    finally:
        password = None
        client.close()


if __name__ == "__main__":
    main()
