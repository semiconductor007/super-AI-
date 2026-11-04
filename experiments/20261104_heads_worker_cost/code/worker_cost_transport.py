"""One bounded delta job; trusted known_hosts, in-memory password, explicit commands."""
from __future__ import annotations
import argparse
import ast
import getpass
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
OLD_EXP = WORK / "experiments/20261103_heads_runtime_and_3d"
BASE = "/mnt/storage/experiments/20261104_heads_worker_cost/server_batches/cost_v001"
SOURCE = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/public_v001/bundle"
ENGINE = "/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache"
COMMAND = ["python", "-u", "-B", "bundle/code/worker_cost_batch.py", "--bundle-root", "bundle",
           "--source-bundle", SOURCE, "--engine-cache", ENGINE, "--output", "runs/cost_abba_v001", "--execute"]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def module(path, name, expected):
    if sha(path) != expected:
        raise ValueError("Frozen helper differs: " + str(path))
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def helpers():
    transport = module(OLD_EXP / "code/round_server_transport.py", "previous_transport",
                       "97d4e97cd9d56bd1b190247eab35c3326aa130d8bf056adb436772203638cb8e")
    assembler = module(OLD_EXP / "code/reference_delta_deploy.py", "previous_assembler",
                       "10db7ca408382cac6dda0916508873568850e72d88a7fe47f32edaad35cc2949")
    # Reuse pure remote/preflight/launcher/collection functions; do not call old
    # job()/main(), mutate their source, or use their deployment/config allowlist.
    transport.EXP = EXP
    return transport, assembler


def configuration(packet):
    path = packet / "delta_spec_v001.json"
    spec = json.loads(path.read_text(encoding="utf-8"))
    if (spec["schema"] != "heads_worker_cost_delta.v1" or spec["old_server_root"] != SOURCE or
            spec["new_server_root"] != BASE or
            spec["old_manifest_sha256"] != "6f4a879831f46ef6c7be38bf782e5722597e55283c1cd165e8b00e4110632c22" or
            len(spec["reuse"]) != 73 or spec["new_member_count"] != len(spec["reuse"]) + len(spec["upload"])):
        raise ValueError("Fixed new scope differs")
    archive = WORK / spec["delta_local_path"]
    if not archive.resolve().is_relative_to(EXP.resolve()) or archive.stat().st_size != spec["delta_bytes"] or sha(archive) != spec["delta_sha256"]:
        raise ValueError("Delta archive differs/escapes experiment")
    cfg = dict(server_base=BASE, execute_command=COMMAND, timeout_seconds=1800,
               status_paths=["runs/cost_abba_v001/batch_receipt.json"])
    return spec, archive, cfg


def assemble_program(assembler, spec):
    needed = ("sha", "save_new", "safe_name", "contained", "exact", "rows_of", "check_mapping", "assemble")
    code = "from pathlib import Path, PurePosixPath\nimport hashlib,json,shutil,stat,zipfile,subprocess,sys\n"
    code += "\n\n".join(inspect.getsource(getattr(assembler, name)) for name in needed)
    code += "\nspec = " + repr(spec) + "\n"
    code += """
base=Path(spec['new_server_root'])
result=assemble(spec, spec['old_server_root'], base, base/'worker_delta_v001.zip')
cmd=[sys.executable,'-B',str(base/'bundle/code/worker_cost_batch.py'),'--bundle-root',str(base/'bundle'),
     '--source-bundle',spec['old_server_root'],'--engine-cache',ENGINE_PATH,'--output',str(base/'deploy_plan_only')]
proc=subprocess.run(cmd,capture_output=True,text=True,timeout=120)
receipt=dict(exit_code=proc.returncode,stdout=proc.stdout,stderr=proc.stderr,model_runs=0,**result)
save_new(base/'deploy_verify.json',receipt)
if proc.returncode: raise RuntimeError('Pure deploy plan gate failed: '+proc.stderr)
print(json.dumps(receipt))
""".replace("ENGINE_PATH", repr(ENGINE))
    ast.parse(code)
    return code


def preflight(transport, client, cfg):
    result = transport.preflight(client, "cost", cfg)
    code = """import os,json
from pathlib import Path
related=[]
for p in Path('/proc').iterdir():
 if not p.name.isdigit() or int(p.name)==os.getpid():continue
 try:args=(p/'cmdline').read_bytes().decode('utf-8','replace').split(chr(0))
 except (OSError,ProcessLookupError):continue
 if any(Path(a).name in ('worker_cost_batch.py','worker_main.py') or 'heads_worker' in a for a in args if len(a)<300):
  related.append(dict(pid=int(p.name),args=args[:5]))
print(json.dumps(dict(related=related,ready=not related)))
"""
    extra = transport.remote(client, "cost", "worker_occupancy", code)
    if not result["ready"] or not extra["ready"]:
        raise RuntimeError("Existing GPU/model/worker task is active")
    return result


def deploy(transport, assembler, client, spec, archive, cfg):
    preflight(transport, client, cfg)
    identity = dict(delta_sha256=spec["delta_sha256"], delta_bytes=spec["delta_bytes"],
                    manifest_sha256=spec["new_manifest_sha256"])
    code = "from pathlib import Path\nimport json,hashlib\nbase=Path(" + repr(BASE) + ")\nsource=Path(" + repr(SOURCE) + ")\n"
    code += "assert hashlib.sha256((source/'PAYLOAD_MANIFEST.json').read_bytes()).hexdigest()==" + repr(spec["old_manifest_sha256"]) + "\n"
    code += "base.mkdir(parents=True,exist_ok=False)\n(base/'UPLOAD_IDENTITY.json').write_text(" + repr(json.dumps(identity)) + ")\nprint(json.dumps(dict(created=True)))\n"
    transport.remote(client, "cost", "delta_create", code)
    with client.open_sftp() as sftp, archive.open("rb") as f:
        sftp.get_channel().settimeout(120)
        with sftp.open(BASE + "/worker_delta_v001.zip", "wx") as remote:
            remote.set_pipelined(True)
            for block in iter(lambda: f.read(1048576), b""):
                remote.write(block)
    print(json.dumps(transport.remote(client, "cost", "delta_assemble", assemble_program(assembler, spec), 180)), flush=True)


def diagnose_program():
    """Read only three bounded preparation receipts; no run/deploy mutation."""
    code = "from pathlib import Path\nimport json,hashlib\nbase=Path(" + repr(BASE) + ")\n"
    code += """
allowed=('deploy_verify.json','deploy_plan_only/batch_receipt.json','deploy_plan_only/plan.json')
result={}
for name in allowed:
 p=base/name
 if not p.exists():
  result[name]=dict(exists=False)
  continue
 if p.is_symlink() or not p.resolve().is_relative_to(base.resolve()) or not p.is_file():
  raise ValueError('Diagnostic path is not a contained regular receipt')
 if p.stat().st_size>200000:
  raise ValueError('Diagnostic receipt exceeds fixed 200KB bound')
 blob=p.read_bytes()
 result[name]=dict(exists=True,bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest(),content=json.loads(blob))
print(json.dumps(dict(read_only=True,model_runs_started=0,receipts=result)))
"""
    ast.parse(code)
    return code


def source_audit_program():
    """Read-only audit of exactly the original 97 manifest members."""
    code = "from pathlib import Path, PurePosixPath\nimport json,hashlib\nsource=Path(" + repr(SOURCE) + ")\n"
    code += """
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1048576),b''):h.update(block)
 return h.hexdigest()
manifest=source/'PAYLOAD_MANIFEST.json'
expected_manifest='6f4a879831f46ef6c7be38bf782e5722597e55283c1cd165e8b00e4110632c22'
if manifest.is_symlink() or sha(manifest)!=expected_manifest:raise ValueError('Original manifest identity differs')
rows=json.loads(manifest.read_text(encoding='utf-8'))['files']
if len(rows)!=97 or len({r['path'] for r in rows})!=97:raise ValueError('Original 97-member inventory differs')
verified=[];differences=[]
for row in rows:
 rel=PurePosixPath(row['path'])
 if rel.is_absolute() or '..' in rel.parts or str(rel)!=row['path'] or '\\\\' in row['path'] or ':' in row['path']:
  raise ValueError('Unsafe manifest member')
 target=source
 for part in rel.parts:
  target=target/part
  if target.is_symlink():raise ValueError('Symlink source member')
 if not target.resolve().is_relative_to(source.resolve()):raise ValueError('Source member escaped root')
 if not target.is_file():
  differences.append(dict(path=row['path'],exists=target.exists(),expected_bytes=row['bytes'],expected_sha256=row['sha256']))
  continue
 actual=dict(bytes=target.stat().st_size,sha256=sha(target))
 if actual['bytes']!=row['bytes'] or actual['sha256']!=row['sha256']:
  differences.append(dict(path=row['path'],exists=True,expected_bytes=row['bytes'],expected_sha256=row['sha256'],actual=actual))
 else:verified.append(row['path'])
rule=source/'rules/AGENTS.md'
rule_text=rule.read_text(encoding='utf-8') if rule.is_file() and not rule.is_symlink() and rule.stat().st_size<=100000 else None
print(json.dumps(dict(read_only=True,manifest_sha256=expected_manifest,members=97,verified_members=len(verified),
                     verified_paths=verified,differences=differences,rules_text=rule_text,model_runs=0)))
"""
    ast.parse(code)
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", type=Path, default=EXP / "runs/packet_v002")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    transport, assembler = helpers()
    spec, archive, cfg = configuration(a.packet.resolve())
    program = assemble_program(assembler, spec)
    if a.check:
        ast.parse(Path(__file__).read_text(encoding="utf-8"))
        ast.parse(diagnose_program())
        ast.parse(source_audit_program())
        print(json.dumps(dict(syntax_valid=True, assembly_template_valid=True, delta_sha256=sha(archive),
                              diagnostic_template_valid=True, source_audit_template_valid=True, command=COMMAND, network_calls=0, model_runs=0)))
        return
    sys.path.insert(0, str(Path.home() / "AppData/Local/Temp/codex-github-ssh-20261002"))
    import paramiko
    client = paramiko.SSHClient()
    known = Path.home() / ".ssh/known_hosts"
    if not known.is_file():
        raise ValueError("Existing trusted known_hosts is required")
    client.load_system_host_keys(str(known))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass("SSH password (memory only, not logged): ")
    try:
        client.connect("183.222.230.12", port=58340, username="root", password=password,
                       allow_agent=False, look_for_keys=False, timeout=25, auth_timeout=25)
        password = None
        client.get_transport().set_keepalive(30)
        print("CONNECTED. Commands: preflight, deploy, diagnose, source_audit, launch, poll, collect, close", flush=True)
        for line in sys.stdin:
            action = line.strip()
            if action == "close":
                print(json.dumps(transport.remote(client, "cost", "close", "import subprocess,json\np=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)\nprint(json.dumps(dict(gpu=p.stdout,exit_code=p.returncode,instance_power_control=False)))")), flush=True)
                break
            try:
                if action == "preflight":
                    preflight(transport, client, cfg)
                elif action == "deploy":
                    deploy(transport, assembler, client, spec, archive, cfg)
                elif action == "diagnose":
                    print(json.dumps(transport.remote(client, "cost", "diagnose", diagnose_program()), ensure_ascii=False), flush=True)
                elif action == "source_audit":
                    print(json.dumps(transport.remote(client, "cost", "source_audit", source_audit_program()), ensure_ascii=False), flush=True)
                elif action == "launch":
                    preflight(transport, client, cfg)
                    transport.launch(client, "cost", cfg)
                elif action in ("poll", "collect"):
                    getattr(transport, action)(client, "cost", cfg)
                else:
                    raise ValueError("Unknown bounded action")
            except Exception as error:
                print(json.dumps(dict(error_type=type(error).__name__, error=str(error))), flush=True)
            print("READY", flush=True)
    finally:
        password = None
        client.close()


if __name__ == "__main__":
    main()
