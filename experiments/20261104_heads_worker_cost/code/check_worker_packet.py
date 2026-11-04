"""Reconstruct full delta locally, plan only, and validate generated remote code/Bash."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import traceback

EXP = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packet", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    args.packet = args.packet.resolve()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location("checked_worker_transport", EXP / "code/worker_cost_transport.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    transport, assembler = module.helpers()
    delta, archive, cfg = module.configuration(args.packet.resolve())
    report = dict(completed=False, network_calls=0, model_calls=0, checks=[], sources={})
    try:
        old = EXP.parents[1] / "experiments/20261103_heads_runtime_and_3d/runs/runtime_public_payload_v001/fresh_unpack"
        base = out / "reconstructed"
        base.mkdir()
        report["assembly"] = assembler.assemble(delta, old, base, archive)
        report["checks"].append("actual_full_delta_reconstruction_73_copies_sha_crc_exact_inventory")
        command = [sys.executable, "-B", str(base / "bundle/code/worker_cost_batch.py"),
                   "--bundle-root", str(base / "bundle"), "--source-bundle", str(old),
                   "--engine-cache", str(out / "unused_plan_engine"), "--output", str(out / "plan_only")]
        proc = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=120)
        (out / "plan_command.json").write_text(json.dumps(command), encoding="utf-8")
        (out / "plan_console.log").write_text(proc.stdout + proc.stderr, encoding="utf-8")
        (out / "plan_exit_code.txt").write_text(str(proc.returncode), encoding="ascii")
        if proc.returncode:
            raise RuntimeError("Local plan-only failed: " + proc.stderr)
        receipt = json.loads((out / "plan_only/batch_receipt.json").read_text(encoding="utf-8"))
        assert receipt["plan_validated"] and receipt["model_runs_started"] == 0
        report["checks"].append("fresh_reconstruction_actual_plan_only_zero_models")
        program = module.assemble_program(assembler, delta)
        ast.parse(program)
        (out / "remote_assemble.py").write_text(program, encoding="utf-8")
        report["checks"].append("remote_assembly_template_AST")
        captured = []
        class Captured(Exception):
            pass
        def capture(client, name, action, code, timeout=180):
            ast.parse(code)
            captured.append((action, code))
            raise Captured()
        original_remote, original_preflight = transport.remote, transport.preflight
        transport.remote = capture
        transport.preflight = lambda *args: dict(ready=True)
        try:
            for action in ("launch", "poll", "collect"):
                try:
                    getattr(transport, action)(None, "cost", cfg)
                except Captured:
                    pass
        finally:
            transport.remote, transport.preflight = original_remote, original_preflight
        assert len(captured) == 3
        for action, code in captured:
            (out / ("remote_" + action + ".py")).write_text(code, encoding="utf-8")
            if action == "launch":
                tree = ast.parse(code)
                scripts = [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and
                           isinstance(n.value, str) and n.value.startswith("#!/usr/bin/env bash")]
                assert len(scripts) == 1
                script = scripts[0]
                (out / "launch.sh").write_text(script, encoding="utf-8", newline="\n")
                nested = script.split("<<'TIMING_PY'\n", 1)[1].split("\nTIMING_PY", 1)[0]
                ast.parse(nested)
                bash = Path("C:/Program Files/Git/bin/bash.exe") if sys.platform == "win32" else Path("/bin/bash")
                syntax = subprocess.run([str(bash), "-n", str(out / "launch.sh")], capture_output=True, text=True, timeout=15)
                (out / "bash_syntax.log").write_text(syntax.stdout + syntax.stderr, encoding="utf-8")
                assert syntax.returncode == 0
        report["checks"].append("launch_poll_collect_templates_AST_nested_timing_and_bash_n")
        for path in (EXP / "code/worker_cost_batch.py", EXP / "code/worker_cost_transport.py",
                     EXP / "code/prepare_worker_packet.py", EXP / "code/check_worker_packet.py",
                     args.packet / "delta_spec_v001.json", args.packet / "bundle/data/worker_cost_protocol_v001.json"):
            report["sources"][path.relative_to(EXP).as_posix()] = module.sha(path)
        report["completed"] = True
    except BaseException as error:
        report.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        (out / "receipt.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(dict(completed=report["completed"], checks=len(report["checks"]), network_calls=0, model_calls=0, output=str(out))))


if __name__ == "__main__":
    main()
