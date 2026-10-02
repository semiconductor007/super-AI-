#!/usr/bin/env python3
"""Evaluate one audited trained checkpoint without touching prior runs/defaults.

Default behavior prints a plan. --execute installs a new participant package
and runs the unchanged official framework twice (robust, then official).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time

HERE = Path(__file__).resolve().parent
MODULE = "participant.blurball_trained_eval.solution:Solution"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_provenance(checkpoint, provenance_path):
    provenance = json.loads(Path(provenance_path).read_text(encoding="utf-8"))
    if provenance.get("checkpoint_sha256") != digest(checkpoint):
        raise ValueError("Checkpoint hash mismatch in training provenance")
    for key in ("public_validation_gt_used_for_training", "public_validation_gt_used_for_selection"):
        if provenance.get(key) is not False:
            raise ValueError(f"Provenance must explicitly declare {key}=false")
    selection = provenance.get("checkpoint_selection", {})
    epoch = selection.get("selected_epoch")
    if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1:
        raise ValueError("Trained evaluation requires selected_epoch >= 1; epoch 0 is not a trained result")
    if not isinstance(selection.get("rule"), str) or not selection["rule"].strip() or "REPLACE_" in selection["rule"]:
        raise ValueError("Record the actual checkpoint selection rule before public evaluation")
    return provenance


def immutable_snapshot(framework):
    framework = Path(framework)
    integrity_path = framework / ".integrity.json"
    manifest = json.loads(integrity_path.read_text(encoding="utf-8"))
    paths = [integrity_path] + [framework / rel for rel in manifest["protected"]]
    participant = framework / "participant"
    paths += [participant / p for p in ("solution.py", "blurball_solution.py", "blurball_config.json", "bounce_events.py")]
    paths += sorted((participant / "blurball_runtime").rglob("*.py"))
    pretrained = participant / "weights/blurball_best"
    if pretrained.exists():
        paths.append(pretrained)
    # Include protected Python additions/removals, beyond the stored manifest.
    paths += sorted((framework / "core").rglob("*.py"))
    paths += sorted((framework / "scripts").rglob("*.py"))
    return {str(p.relative_to(framework)): digest(p) for p in sorted(set(paths))}


def install_package(framework):
    source = HERE / "blurball_trained_eval"
    destination = Path(framework) / "participant/blurball_trained_eval"
    files = sorted(source.glob("*.py"))
    # Refuse to alter an earlier evaluator with different code.
    for source_file in files:
        target = destination / source_file.name
        if target.exists() and target.read_bytes() != source_file.read_bytes():
            raise FileExistsError(f"Existing evaluation adapter differs: {target}; use a new module/version")
    destination.mkdir(parents=True, exist_ok=True)
    for source_file in files:
        target = destination / source_file.name
        if not target.exists():
            target.write_bytes(source_file.read_bytes())
    return {str(p.relative_to(framework)): digest(p) for p in sorted(destination.glob("*.py"))}


def checked_command(command, log, *, cwd=None, env=None, timeout=60):
    with Path(log).open("w", encoding="utf-8") as handle:
        result = subprocess.run(command, cwd=cwd, env=env, stdout=handle,
                                stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"Command exited {result.returncode}; inspect {log}")
    return result.returncode


def capture_environment(python, out):
    code = '''import json,sys,platform,importlib.metadata as m
packages={}
for name in ["torch","numpy","opencv-python","opencv-python-headless","onnxruntime","onnxruntime-gpu","tensorrt","av"]:
 try: packages[name]=m.version(name)
 except m.PackageNotFoundError: pass
import torch
print(json.dumps({"python":sys.version,"executable":sys.executable,"platform":platform.platform(),"packages":packages,"torch_cuda":torch.version.cuda,"cudnn":torch.backends.cudnn.version(),"cuda_available":torch.cuda.is_available(),"gpu_names":[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},indent=2))
'''
    result = subprocess.run([python, "-c", code], capture_output=True, text=True, timeout=45)
    if result.returncode:
        (out / "environment_error.log").write_text(result.stderr, encoding="utf-8")
        raise RuntimeError("Environment inspection failed")
    environment = json.loads(result.stdout)
    save_json(out / "environment.json", environment)
    if not environment["cuda_available"]:
        raise RuntimeError("CUDA is unavailable; no model evaluation was started")
    checked_command(["nvidia-smi", "--query-gpu=index,name,driver_version,memory.total", "--format=csv"], out / "gpu_inventory.csv")


class GPUSampler:
    def __init__(self, output):
        self.output = Path(output)
        self.done = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        with (self.output / "gpu_samples.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["unix_time", "index", "memory_used_mib", "utilization_percent"])
            while not self.done.is_set():
                try:
                    result = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                    if result.returncode:
                        raise RuntimeError(result.stderr.strip())
                    for row in csv.reader(result.stdout.splitlines()):
                        writer.writerow([time.time(), *[part.strip() for part in row]])
                    handle.flush()
                except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
                    with (self.output / "gpu_monitor_errors.log").open("a", encoding="utf-8") as errors:
                        errors.write(f"{time.time()} {type(exc).__name__}: {exc}\n")
                self.done.wait(0.5)

    def start(self):
        self.thread.start()

    def stop(self):
        self.done.set()
        self.thread.join(timeout=6)


def run_mode(args, mode, root, provenance):
    out = root / ("run_" + mode)
    out.mkdir(exist_ok=False)
    env = os.environ.copy()
    env.pop("BLURBALL_BOUNCE_MODE", None)
    env.update(BLURBALL_EVAL_CHECKPOINT=str(args.checkpoint),
               BLURBALL_EVAL_PROVENANCE=str(args.provenance),
               BLURBALL_EVAL_BOUNCE_MODE=mode)
    command = [args.python, str(args.framework_root / "run.py"),
               "--input", str(args.data_root), "--output", str(out),
               "--solution", MODULE, "--decoder", "gpu", "--timeout-sec", "7200"]
    save_json(out / "invocation.json", {"argv": command, "mode": mode,
                                       "checkpoint_sha256": provenance["checkpoint_sha256"]})
    sampler = GPUSampler(out)
    sampler.start()
    started = time.monotonic()
    result = {"mode": mode, "exit_code": None}
    try:
        result["exit_code"] = checked_command(command, out / "console.log", cwd=args.framework_root,
                                               env=env, timeout=7350)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        result["process_wall_sec"] = time.monotonic() - started
        sampler.stop()
        save_json(out / "process.json", result)
    checked_command([args.python, str(args.framework_root / "validate.py"),
                     "--manifest", str(args.data_root / "manifest.json"),
                     "--predictions", str(out / "predictions.jsonl")], out / "validation.log", cwd=args.framework_root)
    checked_command([args.python, str(args.scorer), "--manifest", str(args.data_root / "manifest.json"),
                     "--gt", str(args.data_root / "gt_public.jsonl"),
                     "--predictions", str(out / "predictions.jsonl"),
                     "--run-status", str(out / "run_status.json"),
                     "--output", str(out / "score.json")], out / "scoring.log")
    score = json.loads((out / "score.json").read_text(encoding="utf-8"))
    if score["scores"]["total_out_of_100"] is None:
        raise RuntimeError(f"Complete scored run not established for {mode}: {score['warnings']}")
    return {"mode": mode, "directory": str(out), "scores": score["scores"],
            "infer_fps": score["performance"]["primary_fps"]}


def run(args):
    for field in ("framework_root", "data_root", "checkpoint", "provenance", "scorer"):
        setattr(args, field, Path(getattr(args, field)).resolve(strict=True))
    args.output_root = Path(args.output_root).resolve()
    if args.output_root == HERE or HERE in args.output_root.parents:
        raise ValueError("Output root must be outside evaluation source directory")
    if args.output_root.exists():
        raise FileExistsError(f"Output root already exists; never overwrite prior results: {args.output_root}")
    provenance = load_provenance(args.checkpoint, args.provenance)
    # All required source references must be readable before any changes.
    before = immutable_snapshot(args.framework_root)
    plan = {"solution": MODULE, "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": provenance["checkpoint_sha256"],
            "trained_epoch": provenance["checkpoint_selection"]["selected_epoch"],
            "modes": ["robust", "official"], "step": 1, "threshold": 0.7,
            "batch_size": 4, "amp": True, "device": "cuda:0",
            "output_root": str(args.output_root),
            "public_validation_scope": "Local reproduction on public validation; not official hidden leaderboard."}
    if not args.execute:
        print(json.dumps({"plan_only": True, **plan}, ensure_ascii=False, indent=2))
        return 0
    root = args.output_root
    root.mkdir(parents=True, exist_ok=False)
    save_json(root / "evaluation_plan.json", plan)
    save_json(root / "training_provenance.json", provenance)
    # Freeze one exact checkpoint for BOTH modes, even if training later writes a newer best.
    checkpoint_copy = root / ("checkpoint_" + provenance["checkpoint_sha256"][:12] + ".pth")
    shutil.copyfile(args.checkpoint, checkpoint_copy)
    if digest(checkpoint_copy) != provenance["checkpoint_sha256"]:
        raise ValueError("Checkpoint changed during snapshot; evaluation did not start")
    args.checkpoint = checkpoint_copy
    args.provenance = root / "training_provenance.json"
    save_json(root / "immutable_before.json", before)
    report = {"status": "running", "runs": []}
    try:
        checked_command([args.python, str(args.framework_root / "integrity.py"), "--verify"], root / "integrity_before.log")
        adapter_hashes = install_package(args.framework_root)
        save_json(root / "evaluation_source_hashes.json", {**adapter_hashes, str(Path(__file__).resolve()): digest(__file__), str(args.scorer): digest(args.scorer)})
        source_copy = root / "evaluation_source"
        shutil.copytree(HERE, source_copy, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        capture_environment(args.python, root)
        for mode in ("robust", "official"):
            report["runs"].append(run_mode(args, mode, root, provenance))
        report["status"] = "complete"
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        try:
            after = immutable_snapshot(args.framework_root)
            save_json(root / "immutable_after.json", after)
            report["immutable_files_unchanged"] = before == after
            if before != after:
                report.update(status="failed", immutable_violation=True)
            checked_command([args.python, str(args.framework_root / "integrity.py"), "--verify"], root / "integrity_after.log")
            report["protected_integrity_passed"] = True
        except Exception as exc:
            report.update(status="failed", integrity_error=f"{type(exc).__name__}: {exc}")
        save_json(root / "evaluation_summary.json", report)
    if report["status"] != "complete":
        raise RuntimeError("Evaluation or immutable-file verification failed; see evaluation_summary.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--framework-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--provenance", required=True, type=Path)
    parser.add_argument("--scorer", required=True, type=Path)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--execute", action="store_true", help="Run complete evaluation; omission only prints the plan")
    args = parser.parse_args()
    try:
        return run(args)
    except (ValueError, OSError, KeyError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
