"""One frozen two-scope table CPU speed job through unchanged existing SSH transport helpers."""
from __future__ import annotations

import argparse
import ast
import getpass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
HELPER = ROOT / "experiments/20261103_heads_runtime_and_3d/code/round_server_transport.py"
HELPER_SHA = "97d4e97cd9d56bd1b190247eab35c3326aa130d8bf056adb436772203638cb8e"
FIXED = {
    "server_base": "/mnt/storage/experiments/20261107_geometry_consistency_speed/server_batches/table_speed_v001",
    "verify_command": ["python", "-B", "code/server_speed_batch.py", "--bundle-root", ".",
                       "--output", "../deploy_plan_only"],
    "execute_command": ["python", "-u", "-B", "bundle/code/server_speed_batch.py", "--bundle-root", "bundle",
                        "--output", "runs/table_speed_v001", "--execute"],
    "status_paths": ["runs/table_speed_v001/batch_receipt.json"],
    "timeout_seconds": 1800,
}


def helper():
    if hashlib.sha256(HELPER.read_bytes()).hexdigest() != HELPER_SHA:
        raise ValueError("Existing transport helper changed")
    spec = importlib.util.spec_from_file_location("table_speed_previous_transport", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.EXP, module.ROOT = EXP, ROOT
    return module


def configuration(packet, transport):
    cfg = json.loads((packet / "job.json").read_text(encoding="utf-8"))
    if any(cfg.get(key) != value for key, value in FIXED.items()):
        raise ValueError("Table-speed job path, command or budget differs")
    transport.safe(cfg["archive_local_path"])
    archive = (ROOT / cfg["archive_local_path"]).resolve()
    if not archive.is_relative_to(EXP.resolve()):
        raise ValueError("Archive is outside this experiment")
    if archive.stat().st_size != cfg["archive_bytes"] or transport.sha(archive) != cfg["archive_sha256"]:
        raise ValueError("Prepared archive changed")
    with zipfile.ZipFile(archive) as stream:
        names = stream.namelist()
        rows = json.loads(stream.read("PAYLOAD_MANIFEST.json"))["files"]
        indexed = {row["path"]: row for row in rows}
        if (len(names) != len(set(names)) or len(indexed) != len(rows) or
                set(names) != set(indexed) | {"PAYLOAD_MANIFEST.json"} or stream.testzip() is not None):
            raise ValueError("Prepared inventory or CRC differs")
        for name in names:
            transport.safe(name)
            if name in indexed:
                data, row = stream.read(name), indexed[name]
                if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                    raise ValueError("Prepared member differs: " + name)
    return cfg, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packet", type=Path, default=EXP / "runs/packet_v001")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    transport = helper()
    cfg, members = configuration(args.packet.resolve(), transport)
    if args.check:
        ast.parse(Path(__file__).read_text(encoding="utf-8"))
        print(json.dumps(dict(syntax_valid=True, inventory_valid=True, archive_sha256=cfg["archive_sha256"],
                              members=members, command=cfg["execute_command"], network_calls=0, model_runs=0)))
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
        client.connect("183.222.230.12", port=58340, username="root", password=password,
                       allow_agent=False, look_for_keys=False, timeout=25, auth_timeout=25)
        password = None
        client.get_transport().set_keepalive(30)
        print("CONNECTED. Commands: preflight, deploy, launch, poll, collect, close", flush=True)
        for line in sys.stdin:
            action = line.strip()
            if action == "close":
                break
            try:
                if action not in {"preflight", "deploy", "launch", "poll", "collect"}:
                    raise ValueError("Unknown full-runtime job action")
                getattr(transport, action)(client, "table_speed", cfg)
            except Exception as error:
                print(json.dumps(dict(error_type=type(error).__name__, error=str(error))), flush=True)
            print("READY", flush=True)
    finally:
        password = None
        client.close()


if __name__ == "__main__":
    main()
