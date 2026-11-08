#!/usr/bin/env python3
"""Standalone public-input release checks; no training, scoring, or platform anchor."""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import traceback


ALIAS = "participant.release_main_v001:Solution"
XY_TOLERANCE = 1e-6
PROBE = r'''
import json
import av
import torch
import torchvision
from torchvision.ops import nms
assert torch.cuda.is_available(), "CUDA unavailable"
checks = {}
for device in ("cpu", "cuda:0"):
    boxes = torch.tensor([[0., 0., 2., 2.], [0., 0., 2., 2.]], device=device)
    scores = torch.tensor([0.9, 0.8], device=device)
    assert nms(boxes, scores, 0.5).tolist() == [0]
    checks[device] = {"nms": "ok"}
torch.cuda.synchronize()
print(json.dumps({"torch": torch.__version__, "torchvision": torchvision.__version__,
    "pyav": av.__version__, "av_libraries": av.library_versions,
    "cuda_devices": torch.cuda.device_count(), "detection_ops": checks}))
'''


def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)
                          + "\n", encoding="utf-8")


def inside(root, relative):
    if Path(relative).is_absolute():
        raise ValueError(f"Absolute payload path: {relative}")
    path = (root / relative).resolve()
    path.relative_to(root)
    return path


def verify_payload(bundle):
    manifest = bundle / "PAYLOAD_MANIFEST.json"
    entries = read_json(manifest)["files"]
    if not entries:
        raise ValueError("Empty payload manifest")
    seen = set()
    for item in entries:
        name = item["path"]
        if name in seen or name == "PAYLOAD_MANIFEST.json":
            raise ValueError(f"Duplicate/self manifest entry: {name}")
        seen.add(name)
        path = inside(bundle, name)
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"Payload absent or size mismatch: {name}")
        if digest(path) != item["sha256"]:
            raise ValueError(f"Payload SHA256 mismatch: {name}")
    return {"path": str(manifest), "sha256": digest(manifest), "files": len(entries)}, seen


def input_spec(bundle, task, covered):
    root = bundle / "inputs" / task
    if not root.is_dir():
        root = bundle / "participant" / task / "public_data"
    manifest = root / "manifest.json"
    videos = read_json(manifest)["videos"]
    expected_count = 15 if task == "pingpang" else 2
    ids = [v["video_id"] for v in videos]
    if len(videos) != expected_count or len(set(ids)) != len(ids):
        raise ValueError(f"Unexpected public video list for {task}")
    for path in [manifest] + [inside(root.resolve(), v["path"]) for v in videos]:
        name = path.resolve().relative_to(bundle).as_posix()
        if name not in covered or not path.is_file():
            raise ValueError(f"Public input is absent or not sealed: {name}")
    if any(int(v["n_frames"]) <= 0 for v in videos):
        raise ValueError(f"Invalid frame counts: {task}")
    if task == "pingpang" and sum(int(v["n_frames"]) for v in videos) != 2109:
        raise ValueError("Pingpang public input must contain 2109 frames")
    return root.resolve(), videos


def predictions(path):
    def bad_constant(value):
        raise ValueError(f"Nonfinite JSON number: {value}")
    rows = [json.loads(line, parse_constant=bad_constant)
            for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"Prediction must be an object: {path}")
    return rows


def compare_predictions(left, right):
    """Ignore row/key ordering; retain multiplicity; fixed 1e-6 pixel tolerance."""
    def group(path):
        result = collections.defaultdict(list)
        for row in predictions(path):
            if not isinstance(row.get("video_id"), str) or type(row.get("frame_id")) is not int:
                raise ValueError(f"Invalid pingpang prediction identity: {path}")
            if any(type(row.get(k)) not in (int, float) or not math.isfinite(row[k])
                   for k in ("x", "y")):
                raise ValueError(f"Invalid pingpang coordinates: {path}")
            result[(row["video_id"], row["frame_id"])].append(row)
        return {key: sorted(rows, key=lambda r: (r["x"], r["y"]))
                for key, rows in result.items()}
    first, second = group(left), group(right)
    differences = []
    for key in sorted(set(first) | set(second)):
        a, b = first.get(key, []), second.get(key, [])
        if len(a) != len(b):
            differences.append({"video_id": key[0], "frame_id": key[1],
                                "reason": "event_count", "left": a, "right": b})
            continue
        for old, new in zip(a, b):
            dx, dy = abs(old["x"] - new["x"]), abs(old["y"] - new["y"])
            old_structure = {k: v for k, v in old.items() if k not in ("x", "y")}
            new_structure = {k: v for k, v in new.items() if k not in ("x", "y")}
            if old_structure != new_structure or max(dx, dy) > XY_TOLERANCE:
                differences.append({"video_id": key[0], "frame_id": key[1],
                    "reason": "structure_or_xy", "abs_dx": dx, "abs_dy": dy,
                    "left": old, "right": new})
    return {"left": str(left), "right": str(right), "left_sha256": digest(left),
            "right_sha256": digest(right), "xy_tolerance": XY_TOLERANCE,
            "equal": not differences, "differences": differences}


def command_env(task_root):
    cleared = {"DECODER", "SOLUTION", "PYTHONPATH", "CUDA_VISIBLE_DEVICES"}
    env = {key: value for key, value in os.environ.items()
           if key not in cleared and not key.startswith("PINGPANG_")}
    env["PYTHONPATH"] = str(task_root)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["SOLUTION"] = ALIAS
    env["CUDA_VISIBLE_DEVICES"] = "0"
    torch_lib = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "torch" / "lib"
    env["LD_LIBRARY_PATH"] = str(torch_lib) + (":" + env["LD_LIBRARY_PATH"]
                                               if env.get("LD_LIBRARY_PATH") else "")
    return env


def run_command(name, argv, cwd, output, receipt, save, timeout=120, model_run=False):
    directory = output / "commands" / name
    directory.mkdir(parents=True, exist_ok=False)
    item = {"name": name, "argv": [str(x) for x in argv], "cwd": str(cwd),
            "timeout_seconds": timeout, "started_at": now(), "exit_code": None,
            "console_log": str(directory / "console.log"), "timed_out": False}
    env = command_env(cwd)
    item["effective_environment"] = {key: env[key] for key in
        ("PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "PYTHONUNBUFFERED", "SOLUTION",
         "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")}
    item["cleared_environment_names"] = sorted(key for key in os.environ
        if key.startswith("PINGPANG_") or key in ("DECODER", "SOLUTION", "PYTHONPATH", "CUDA_VISIBLE_DEVICES"))
    receipt["commands"].append(item)
    write_json(directory / "command.json", item)
    save()
    started = time.monotonic()
    process = None
    try:
        with (directory / "console.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(item["argv"], cwd=str(cwd), env=env,
                stdout=log, stderr=subprocess.STDOUT, start_new_session=(os.name == "posix"))
            item["pid"] = process.pid
            if model_run:
                receipt["model_runs_started"] += 1
            save()
            try:
                item["exit_code"] = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                item["timed_out"] = True
                if os.name == "posix":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                item["exit_code"] = process.wait(timeout=30)
                raise RuntimeError(f"Command timed out: {name}")
    except BaseException:
        if process is not None and process.poll() is None:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
            item["exit_code"] = process.wait(timeout=30)
        raise
    finally:
        item["finished_at"] = now()
        item["elapsed_seconds"] = time.monotonic() - started
        write_json(directory / "command.json", item)
        save()
    if item["exit_code"] != 0:
        raise RuntimeError(f"Command failed: {name}, exit {item['exit_code']}")
    return (directory / "console.log").read_text(encoding="utf-8", errors="replace")


def validate_run(path, videos, task, expected_backend):
    status = read_json(path / "run_status.json")
    records = status["videos"]
    rows = predictions(path / "predictions.jsonl")
    expected_ids = [v["video_id"] for v in videos]
    counts = collections.Counter(row["video_id"] for row in rows)
    errors = []
    if status.get("status") != "ok" or status.get("validation", {}).get("n_errors") != 0:
        errors.append("runner status/official prediction validation failed")
    if [r["video_id"] for r in records] != expected_ids:
        errors.append("processed video list/order differs from manifest")
    by_id = {v["video_id"]: v for v in videos}
    for row in records:
        vid = row["video_id"]
        if vid not in by_id or row.get("status") != "ok" or row.get("frames") != int(by_id[vid]["n_frames"]):
            errors.append(f"video failed or incomplete frames: {vid}")
        if row.get("cpu_fallback") or row.get("predictions") != counts[vid]:
            errors.append(f"unexpected fallback or prediction count: {vid}")
    total_frames = sum(int(v["n_frames"]) for v in videos)
    totals = status["totals"]
    for key, expected in {"videos": len(videos), "ok": len(videos), "failed": 0,
                          "skipped": 0, "cpu_fallback": 0, "frames": total_frames,
                          "predictions": len(rows)}.items():
        if totals.get(key) != expected:
            errors.append(f"totals.{key}: expected {expected}, got {totals.get(key)}")
    if status["validation"].get("n_lines") != len(rows) or set(counts) - set(expected_ids):
        errors.append("prediction line count/video IDs mismatch")
    log_path = path / "run.log"
    if not log_path.is_file() or f"solution={ALIAS}" not in log_path.read_text(encoding="utf-8"):
        errors.append("run.log does not identify the explicit release alias")
    backend = status.get("solution_info", {}).get("backend")
    if backend != expected_backend:
        errors.append(f"backend: expected {expected_backend}, got {backend}")
    size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    if size > 1024 ** 3:
        errors.append("task output exceeds 1 GiB")
    result = {"task": task, "output": str(path), "valid": not errors, "errors": errors,
        "backend": backend, "timing": status.get("timing"), "performance": status.get("performance"),
        "totals": totals, "validation": status.get("validation"), "output_bytes": size,
        "predictions_sha256": digest(path / "predictions.jsonl")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--timeout-sec", type=int, default=900)
    args = parser.parse_args()
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    if args.timeout_sec <= 0 or args.timeout_sec > 900:
        parser.error("--timeout-sec must be in 1..900")
    if output == bundle or bundle in output.parents:
        parser.error("output must be outside the immutable bundle")
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"schema": "main_release_acceptance.v1", "started_at": now(), "completed": False,
        "plan_validated": False, "model_runs_started": 0, "status": "checking_plan",
        "execute": args.execute, "bundle_root": str(bundle), "output": str(output),
        "python": sys.executable, "solution": ALIAS, "commands": [], "runs": [],
        "scope": "public inputs only; no training/scoring/confirmation33; explicit run.py, not platform anchor"}
    def save():
        write_json(output / "batch_receipt.json", receipt)
    save()
    exit_code = 1
    try:
        receipt["payload"], covered = verify_payload(bundle)
        reference = bundle / "reference" / "pingpang_predictions.jsonl"
        if reference.relative_to(bundle).as_posix() not in covered:
            raise ValueError("Frozen pingpang reference is mandatory and must be sealed")
        compare_predictions(reference, reference)
        specs = {task: input_spec(bundle, task, covered) for task in ("pingpang", "basketball")}
        project = bundle / "participant"
        for task in specs:
            for name in ("run.py", "integrity.py", "scripts/check_env.py", "participant/release_main_v001.py"):
                relative = (project / task / name).relative_to(bundle).as_posix()
                if relative not in covered:
                    raise ValueError(f"Mandatory runtime file not sealed: {relative}")
        receipt["reference"] = {"path": str(reference), "sha256": digest(reference),
                                "prediction_lines": len(predictions(reference))}
        receipt["plan"] = [{"name": name, "task": task, "input": str(specs[task][0]),
            "videos": len(specs[task][1]), "frames": sum(int(v["n_frames"]) for v in specs[task][1]),
            "expected_backend": backend, "timeout_seconds": args.timeout_sec}
            for name, task, backend in (("pingpang_cold", "pingpang", "tensorrt_built"),
                ("pingpang_warm", "pingpang", "tensorrt_cached"),
                ("basketball_cold", "basketball", "tensorrt_built"))]
        receipt["preflight_plan"] = ["nvidia-smi -L", "no active compute GPU processes",
            "both tasks integrity.py --verify", "both tasks scripts/check_env.py",
            "torchvision CPU/CUDA nms plus PyAV version receipt", "no active compute GPU processes"]
        receipt["plan_validated"] = True
        receipt["status"] = "plan_validated"
        save()
        if not args.execute:
            exit_code = 0
            return exit_code
        if os.name != "posix":
            raise RuntimeError("--execute is intended for the Linux competition server")
        receipt["status"] = "preflight"
        def command(name, argv, cwd=project, timeout=120, model_run=False):
            return run_command(name, argv, cwd, output, receipt, save, timeout, model_run)
        command("gpu_inventory", ["nvidia-smi", "-L"], timeout=30)
        def idle(name):
            response = command(name, ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                                      "--format=csv,noheader,nounits"], timeout=30)
            lines = [s.strip() for s in response.splitlines() if s.strip()]
            if lines and lines != ["No running processes found"]:
                raise RuntimeError(f"GPU occupied or occupancy unknown: {lines}")
        idle("gpu_idle_before")
        for task in specs:
            root = project / task
            command(f"{task}_integrity", [sys.executable, "-B", root / "integrity.py", "--verify"], root)
            command(f"{task}_environment", [sys.executable, "-B", root / "scripts" / "check_env.py"], root)
        probe = command("extra_environment", [sys.executable, "-B", "-c", PROBE])
        receipt["extra_environment"] = json.loads(probe.strip().splitlines()[-1])
        idle("gpu_idle_after_probe")
        receipt["status"] = "running"
        for item in receipt["plan"]:
            task, name = item["task"], item["name"]
            destination = output / "runs" / name
            destination.mkdir(parents=True, exist_ok=False)
            if name == "pingpang_warm":
                cache = output / "runs" / "pingpang_cold" / "trt_cache"
                if not cache.is_dir() or not list(cache.rglob("*.engine")):
                    raise RuntimeError("Cold run produced no TensorRT engine cache")
                shutil.copytree(cache, destination / "trt_cache")
                item["cache_copied_from"] = str(cache)
                item["cache_sha256"] = {p.relative_to(cache).as_posix(): digest(p)
                                        for p in cache.rglob("*") if p.is_file()}
            elif (destination / "trt_cache").exists():
                raise RuntimeError(f"Cold output unexpectedly contains cache: {name}")
            argv = [sys.executable, "-B", project / task / "run.py", "--input", specs[task][0],
                    "--output", destination, "--solution", ALIAS, "--decoder", "gpu",
                    "--timeout-sec", str(args.timeout_sec)]
            save()
            command(name, argv, project / task, timeout=args.timeout_sec, model_run=True)
            result = validate_run(destination, specs[task][1], task, item["expected_backend"])
            receipt["runs"].append(result)
            write_json(output / f"{name}_acceptance_check.json", result)
            save()
            if not result["valid"]:
                raise RuntimeError(f"Run acceptance failed: {name}: {result['errors']}")
        receipt["paired_task_output_bytes"] = {
            "cold_pingpang_plus_basketball": receipt["runs"][0]["output_bytes"] + receipt["runs"][2]["output_bytes"],
            "warm_pingpang_plus_basketball": receipt["runs"][1]["output_bytes"] + receipt["runs"][2]["output_bytes"]}
        if any(value > 1024 ** 3 for value in receipt["paired_task_output_bytes"].values()):
            raise RuntimeError("Paired task outputs exceed the 1 GiB joint output allowance")
        cold = output / "runs" / "pingpang_cold" / "predictions.jsonl"
        warm = output / "runs" / "pingpang_warm" / "predictions.jsonl"
        comparisons = {"cold_vs_warm": compare_predictions(cold, warm),
                       "cold_vs_reference": compare_predictions(cold, reference),
                       "warm_vs_reference": compare_predictions(warm, reference)}
        write_json(output / "prediction_comparison.json", comparisons)
        receipt["comparisons"] = {key: {"equal": item["equal"], "differences": len(item["differences"])}
                                  for key, item in comparisons.items()}
        receipt["comparison_file"] = str(output / "prediction_comparison.json")
        receipt["completed"] = True
        receipt["status"] = "completed" if all(v["equal"] for v in comparisons.values()) else "inconclusive"
        if receipt["status"] == "inconclusive":
            receipt["note"] = "Runs valid but fixed prediction equivalence not established; no retry or tuning performed."
        exit_code = 0
    except BaseException as exc:
        receipt["status"] = "failed"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["traceback"] = traceback.format_exc()
        exit_code = 1
    finally:
        receipt["finished_at"] = now()
        save()
        print(json.dumps({key: receipt[key] for key in
            ("status", "completed", "plan_validated", "model_runs_started")}, ensure_ascii=False), flush=True)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
