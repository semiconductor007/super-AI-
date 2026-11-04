"""Verify isolated source restoration and unchanged ABBA inference, without network/models."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback

EXP = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(completed=False, checks=[], model_runs=0, network_calls=0, GT_read=False)
    recovery = load(EXP / "code/worker_cost_recovery_transport.py", "recovery_transport_check")
    module = recovery.implementation()
    transport, assembler = module.helpers()
    try:
        source_spec, source_archive = recovery.restoration_config(module, EXP / "runs/source_restore_packet_v001")
        cost_spec, cost_archive, cfg = module.configuration(EXP / "runs/packet_v003")
        old = EXP.parents[1] / "experiments/20261103_heads_runtime_and_3d/runs/runtime_public_payload_v001/fresh_unpack"
        before = module.sha(old / "rules/AGENTS.md")
        source_base = out / "restored_source"
        source_base.mkdir()
        result["source_assembly"] = assembler.assemble(source_spec, old, source_base, source_archive)
        restored = source_base / "bundle"
        assert module.sha(restored / "PAYLOAD_MANIFEST.json") == source_spec["old_manifest_sha256"]
        assert module.sha(restored / "rules/AGENTS.md") == before == "b3065b5e4155caf78725d26c5a8d52199f563804dfb9034908db0b753bb1d180"
        assert module.sha(old / "rules/AGENTS.md") == before
        prior_helper = load(restored / "code/public_heads_batch.py", "restored_public_helper_check")
        old_protocol, native = prior_helper.verify_assets(restored)
        result["checks"].append("new_source_exact_97_original_members_and_manifest_original_rules_byte_identity")
        cost_base = out / "new_cost"
        cost_base.mkdir()
        result["cost_assembly"] = assembler.assemble(cost_spec, restored, cost_base, cost_archive)
        packet2 = EXP / "runs/packet_v002/bundle"
        packet3 = cost_base / "bundle"
        p2 = json.loads((packet2 / "data/worker_cost_protocol_v001.json").read_text(encoding="utf-8"))
        p3 = json.loads((packet3 / "data/worker_cost_protocol_v001.json").read_text(encoding="utf-8"))
        changed = [key for key in sorted(set(p2) | set(p3)) if p2.get(key) != p3.get(key)]
        assert changed == ["created_at_utc", "source_server_bundle"]
        assert module.sha(packet2 / "code/worker_cost_batch.py") == module.sha(packet3 / "code/worker_cost_batch.py")
        assert module.sha(packet2 / "version/runtime_manifest.json") == module.sha(packet3 / "version/runtime_manifest.json")
        result["protocol_changed_keys"] = changed
        result["checks"].append("only_source_path_and_creation_timestamp_change_no_runtime_weights_batch_or_identity_gate_change")
        command = [sys.executable, "-B", str(packet3 / "code/worker_cost_batch.py"), "--bundle-root", str(packet3),
                   "--source-bundle", str(restored), "--engine-cache", str(out / "unused_engine"), "--output", str(out / "plan_only")]
        proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=120)
        (out / "plan_command.json").write_text(json.dumps(command), encoding="utf-8")
        (out / "plan_console.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        (out / "plan_exit_code.txt").write_text(str(proc.returncode), encoding="ascii")
        assert proc.returncode == 0
        plan_receipt = json.loads((out / "plan_only/batch_receipt.json").read_text(encoding="utf-8"))
        assert plan_receipt["plan_validated"] and plan_receipt["model_runs_started"] == 0
        result["checks"].append("actual_plan_only_against_fully_restored_source_exit_zero")
        scripts = {"remote_restore.py": recovery.restore_program(assembler, source_spec),
                   "remote_cost_assemble.py": module.assemble_program(assembler, cost_spec)}
        for name, code in scripts.items():
            ast.parse(code)
            (out / name).write_text(code, encoding="utf-8")
        captured = []
        class Captured(Exception):
            pass
        def capture(client, name, action, code, timeout=180):
            ast.parse(code); captured.append(code); raise Captured()
        old_remote, old_preflight = transport.remote, transport.preflight
        transport.remote, transport.preflight = capture, lambda *args: dict(ready=True)
        try:
            transport.launch(None, "cost", cfg)
        except Captured:
            pass
        finally:
            transport.remote, transport.preflight = old_remote, old_preflight
        assert len(captured) == 1
        tree = ast.parse(captured[0])
        shell = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
                 and n.value.startswith("#!/usr/bin/env bash")][0]
        ast.parse(shell.split("<<'TIMING_PY'\n", 1)[1].split("\nTIMING_PY", 1)[0])
        (out / "launch.sh").write_text(shell, encoding="utf-8", newline="\n")
        bash = "C:/Program Files/Git/bin/bash.exe" if sys.platform == "win32" else "/bin/bash"
        syntax = subprocess.run([bash, "-n", str(out / "launch.sh")], capture_output=True, text=True, timeout=15)
        assert syntax.returncode == 0
        result["checks"].append("restoration_cost_remote_AST_and_new_base_launcher_bash_n_nested_python")
        paths = [EXP / "code" / name for name in ("worker_cost_batch.py", "worker_cost_transport.py",
                 "worker_cost_recovery_transport.py", "prepare_worker_recovery_packet.py", "check_worker_recovery_packet.py")]
        paths += [EXP / "runs/packet_v003/bundle/data/worker_cost_protocol_v001.json",
                  EXP / "runs/packet_v003/delta_spec_v001.json", EXP / "runs/source_restore_packet_v001/restore_spec_v001.json"]
        result["source_sha256"] = {p.relative_to(EXP).as_posix(): module.sha(p) for p in paths}
        result["completed"] = True
    except BaseException as error:
        result.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        (out / "receipt.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(dict(completed=result["completed"], checks=len(result["checks"]), model_runs=0, network_calls=0, output=str(out))))


if __name__ == "__main__":
    main()
