"""Restore original rules into a new immutable source copy, then run the frozen job at a new base."""
import argparse
import ast
import getpass
import importlib.util
import inspect
import json
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
ORIGINAL_SOURCE = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/public_v001/bundle"
RESTORE_BASE = "/mnt/storage/experiments/20261104_heads_worker_cost/server_batches/source_restore_v001"
SOURCE = RESTORE_BASE + "/bundle"
BASE = "/mnt/storage/experiments/20261104_heads_worker_cost/server_batches/cost_v002"


def implementation():
    path = EXP / "code/worker_cost_transport.py"
    import hashlib
    if hashlib.sha256(path.read_bytes()).hexdigest() != "f2aa1f69153d0bf80bc29d9b0f055799334d2675e330f015fd330cb0508c25cc":
        raise ValueError("Original diagnostic transport identity differs")
    spec = importlib.util.spec_from_file_location("previous_cost_transport", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    # Only fixed source/target paths differ. Do not mutate the original module file.
    module.SOURCE, module.BASE = SOURCE, BASE
    module.COMMAND = ["python", "-u", "-B", "bundle/code/worker_cost_batch.py", "--bundle-root", "bundle",
                     "--source-bundle", SOURCE, "--engine-cache", module.ENGINE,
                     "--output", "runs/cost_abba_v001", "--execute"]
    return module


def restoration_config(module, folder):
    spec = json.loads((folder / "restore_spec_v001.json").read_text(encoding="utf-8"))
    if (spec["schema"] != "heads_worker_source_restore.v1" or spec["old_server_root"] != ORIGINAL_SOURCE or
            spec["new_server_root"] != RESTORE_BASE or len(spec["reuse"]) != 96 or
            [r["path"] for r in spec["upload"]] != ["rules/AGENTS.md"] or spec["new_member_count"] != 97 or
            spec["old_manifest_sha256"] != spec["new_manifest_sha256"] or
            spec["new_manifest_sha256"] != "6f4a879831f46ef6c7be38bf782e5722597e55283c1cd165e8b00e4110632c22" or
            spec["original_source_mutated"] is not False or spec["inference_or_rule_change"] is not False):
        raise ValueError("Restoration scope differs")
    archive = WORK / spec["delta_local_path"]
    if (not archive.resolve().is_relative_to(EXP.resolve()) or archive.stat().st_size != spec["delta_bytes"] or
            module.sha(archive) != spec["delta_sha256"]):
        raise ValueError("Restoration delta differs")
    return spec, archive


def restore_program(assembler, spec):
    needed = ("sha", "save_new", "safe_name", "contained", "exact", "rows_of", "check_mapping", "assemble")
    code = "from pathlib import Path, PurePosixPath\nimport hashlib,json,shutil,stat,zipfile,importlib.util\n"
    code += "\n\n".join(inspect.getsource(getattr(assembler, name)) for name in needed)
    code += "\nspec=" + repr(spec) + "\n"
    code += """
base=Path(spec['new_server_root'])
result=assemble(spec,spec['old_server_root'],base,base/'source_restore_delta_v001.zip')
bundle=base/'bundle'
helper_path=bundle/'code/public_heads_batch.py'
assert hashlib.sha256(helper_path.read_bytes()).hexdigest()=='237e1eceb1112f33724615afef39ebebcfc5d6942de255b21502ba5552a805d6'
loader=importlib.util.spec_from_file_location('restored_original_public_helper',helper_path)
helper=importlib.util.module_from_spec(loader);loader.loader.exec_module(helper)
protocol,index=helper.verify_assets(bundle)
receipt=dict(exit_code=0,restored_original_members=97,model_runs=0,original_source_changed=False,**result)
save_new(base/'restore_verify.json',receipt)
print(json.dumps(receipt))
"""
    ast.parse(code)
    return code


def restore(module, transport, assembler, client, spec, archive, cfg):
    module.preflight(transport, client, cfg)
    code = "from pathlib import Path\nimport json,hashlib\nbase=Path(" + repr(RESTORE_BASE) + ")\nsource=Path(" + repr(ORIGINAL_SOURCE) + ")\n"
    code += "assert hashlib.sha256((source/'PAYLOAD_MANIFEST.json').read_bytes()).hexdigest()==" + repr(spec["old_manifest_sha256"]) + "\n"
    code += "base.mkdir(parents=True,exist_ok=False)\n(base/'UPLOAD_IDENTITY.json').write_text(" + repr(json.dumps(dict(delta_sha256=spec["delta_sha256"], delta_bytes=spec["delta_bytes"]))) + ")\nprint(json.dumps(dict(created=True)))\n"
    transport.remote(client, "cost", "source_restore_create", code)
    with client.open_sftp() as sftp, archive.open("rb") as source:
        sftp.get_channel().settimeout(120)
        with sftp.open(RESTORE_BASE + "/source_restore_delta_v001.zip", "wx") as target:
            target.set_pipelined(True)
            for block in iter(lambda: source.read(1048576), b""):
                target.write(block)
    print(json.dumps(transport.remote(client, "cost", "source_restore_assemble", restore_program(assembler, spec), 180)), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", type=Path, default=EXP / "runs/packet_v003")
    ap.add_argument("--restore-packet", type=Path, default=EXP / "runs/source_restore_packet_v001")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    module = implementation()
    transport, assembler = module.helpers()
    spec, archive, cfg = module.configuration(args.packet.resolve())
    restore_spec, restore_archive = restoration_config(module, args.restore_packet.resolve())
    if args.check:
        ast.parse(Path(__file__).read_text(encoding="utf-8"))
        ast.parse(restore_program(assembler, restore_spec))
        ast.parse(module.assemble_program(assembler, spec))
        print(json.dumps(dict(syntax_valid=True, restore_template_valid=True, cost_template_valid=True,
                             restore_delta_sha256=module.sha(restore_archive), cost_delta_sha256=module.sha(archive),
                             command=cfg["execute_command"], model_runs=0, network_calls=0)))
        return
    sys.path.insert(0, str(Path.home() / "AppData/Local/Temp/codex-github-ssh-20261002"))
    import paramiko
    client = paramiko.SSHClient()
    known = Path.home() / ".ssh/known_hosts"
    if not known.is_file():
        raise ValueError("Existing trusted known_hosts required")
    client.load_system_host_keys(str(known))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass("SSH password (memory only, not logged): ")
    try:
        client.connect("183.222.230.12", port=58340, username="root", password=password, allow_agent=False,
                       look_for_keys=False, timeout=25, auth_timeout=25)
        password = None
        client.get_transport().set_keepalive(30)
        print("CONNECTED. Commands: preflight, restore_source, source_audit, deploy, diagnose, launch, poll, collect, close", flush=True)
        for line in sys.stdin:
            action = line.strip()
            if action == "close":
                print(json.dumps(transport.remote(client, "cost", "close", "import subprocess,json\np=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)\nprint(json.dumps(dict(gpu=p.stdout,exit_code=p.returncode,instance_power_control=False)))")), flush=True)
                break
            try:
                if action == "preflight":
                    module.preflight(transport, client, cfg)
                elif action == "restore_source":
                    restore(module, transport, assembler, client, restore_spec, restore_archive, cfg)
                elif action == "deploy":
                    module.deploy(transport, assembler, client, spec, archive, cfg)
                elif action == "source_audit":
                    print(json.dumps(transport.remote(client, "cost", "restored_source_audit", module.source_audit_program()), ensure_ascii=False), flush=True)
                elif action == "diagnose":
                    print(json.dumps(transport.remote(client, "cost", "recovery_diagnose", module.diagnose_program()), ensure_ascii=False), flush=True)
                elif action == "launch":
                    module.preflight(transport, client, cfg)
                    transport.launch(client, "cost", cfg)
                elif action in ("poll", "collect"):
                    getattr(transport, action)(client, "cost", cfg)
                else:
                    raise ValueError("Unknown bounded recovery action")
            except Exception as error:
                print(json.dumps(dict(error_type=type(error).__name__, error=str(error))), flush=True)
            print("READY", flush=True)
    finally:
        password = None
        client.close()


if __name__ == "__main__":
    main()
