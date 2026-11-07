"""Run the seven frozen candidates once; native CPU decode, GPU0 TRT inference.

Only existing runtime snapshots are launched. No labels, scoring, training,
resampling, source edits, alternative candidates or automatic retries.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import sys
import time
import traceback

CANDIDATES_SHA = "1aef0f824610fb5136da4ffdd7a600c1dce6cddf8e19df273722860f987cae14"
DATA_MANIFEST_SHA = "1ee92468266d0171ef0424035cbd46ac4052aa030b7d74db578e30b2256bd22a"
HELPER_SHA = "237e1eceb1112f33724615afef39ebebcfc5d6942de255b21502ba5552a805d6"
ARM_ORDER = ["OFFICIAL", "STATIC_FINAL", "DENSE_UNION", "WINDOW", "EARLY_UNION",
             "STREAM3D_TABLE_FAST", "MASKED_GAP"]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False) + "\n", encoding="utf-8")


def contained(root, name):
    relative = PurePosixPath(name)
    if relative.is_absolute() or ".." in relative.parts or "\\" in name:
        raise ValueError("Invalid relative packet path: " + name)
    root = Path(root).resolve()
    result = (root / name).resolve()
    if not result.is_relative_to(root):
        raise ValueError("Packet path escapes root")
    return result


def exact(path, digest, size=None):
    if not Path(path).is_file() or sha(path) != digest:
        raise ValueError("Missing/changed frozen file: " + str(path))
    if size is not None and Path(path).stat().st_size != size:
        raise ValueError("Frozen file size differs: " + str(path))


def load_helper():
    """The sealed, already-used process/PID/resource helper; never import a model."""
    helper = Path(__file__).with_name("public_heads_batch.py")
    if not helper.is_file():
        helper = Path(__file__).resolve().parents[3] / (
            "experiments/20261103_heads_runtime_and_3d/code/public_heads_batch.py")
    exact(helper, HELPER_SHA)
    spec = importlib.util.spec_from_file_location("fixed33_process_helper", helper)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_data_metadata(data, manifest):
    """Validate metadata only, including genuine frame counts; no GT dependency."""
    clips = data["clips"]
    ids = data["video_ids"]
    if (data["schema"] != "confirmation33_data.v1"
            or data["input_directory"] != "input/native33"
            or data["expected_video_count"] != 33 or len(clips) != 33
            or len(set(ids)) != 33 or [c["video_id"] for c in clips] != ids
            or [v["video_id"] for v in manifest["videos"]] != ids):
        raise ValueError("Frozen33 metadata scope/order differs")
    for clip, video in zip(clips, manifest["videos"]):
        for key in ("frame_count", "width", "height"):
            if type(clip[key]) is not int or clip[key] <= 0:
                raise ValueError("Invalid native dimensions/frame count")
        for key, other in (("path", "path"), ("width", "width"),
                           ("height", "height"), ("frame_count", "n_frames")):
            if clip[key] != video[other]:
                raise ValueError("Official manifest differs from native metadata")
        pts = clip["pts_seconds"]
        if (len(pts) != clip["frame_count"] or any(not isinstance(t, (int, float))
                or isinstance(t, bool) or not math.isfinite(t) for t in pts)
                or any(b <= a for a, b in zip(pts, pts[1:]))):
            raise ValueError("Native PTS missing/nonfinite/nonmonotonic")
    if sum(c["frame_count"] for c in clips) != data["expected_frame_count"]:
        raise ValueError("Native total frame count differs")


def load_contract(bundle):
    """Return (frozen candidates, label-free data manifest), checking identities."""
    bundle = Path(bundle).resolve()
    exact(bundle / "candidates_v001.json", CANDIDATES_SHA)
    exact(bundle / "data_manifest.json", DATA_MANIFEST_SHA)
    candidates = read(bundle / "candidates_v001.json")
    data = read(bundle / "data_manifest.json")
    protocol = candidates["protocol"]
    if ([arm["name"] for arm in candidates["arms"]] != ARM_ORDER
            or protocol["decoder"] != "cpu" or protocol["model_backend"] != "tensorrt"
            or protocol["visible_gpus"] != "0" or protocol["runs_per_arm"] != 1
            or protocol["force_25FPS"] is not False
            or protocol["no_training_or_parameter_tuning"] is not True):
        raise ValueError("Frozen seven-arm protocol differs")
    if (data["candidates_sha256"] != CANDIDATES_SHA
            or data["scope_sha256"] != candidates["scope_source_sha256"]
            or data["resampling"] is not False or data["transcoding"] is not False):
        raise ValueError("Frozen input scope or original-media policy differs")
    inputs = contained(bundle, data["input_directory"])
    exact(inputs / "manifest.json", data["manifest_sha256"])
    validate_data_metadata(data, read(inputs / "manifest.json"))
    return candidates, data


def verify_bundle(bundle, candidates, data, *, reject_additional_files=True):
    """Check exact copied runtime bytes and original media without decoding."""
    bundle = Path(bundle).resolve()
    count = 0
    for arm in candidates["arms"]:
        runtime = bundle / "versions" / arm["name"] / "participant"
        names = [r["path"] for r in arm["files"]]
        if len(names) != len(set(names)):
            raise ValueError("Duplicate runtime member")
        for row in arm["files"]:
            exact(contained(runtime, row["path"]), row["sha256"], row["bytes"])
            count += 1
        if reject_additional_files:
            actual = {p.relative_to(runtime).as_posix() for p in runtime.rglob("*")
                      if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
            if actual != set(names):
                raise ValueError("Copied runtime contains missing/additional files: " + arm["name"])
    inputs = contained(bundle, data["input_directory"])
    wanted = {"manifest.json"}
    for clip in data["clips"]:
        exact(contained(inputs, clip["path"]), clip["media_sha256"], clip.get("bytes"))
        wanted.add(clip["path"])
    actual = {p.relative_to(inputs).as_posix() for p in inputs.rglob("*") if p.is_file()}
    if actual != wanted:
        raise ValueError("Inference input contains missing/additional files")
    return dict(runtime_files=count, videos=len(data["clips"]),
                frames=data["expected_frame_count"], all_hashes_match=True)


def environment_for(arm, inherited=None):
    env = dict(os.environ if inherited is None else inherited)
    for key in list(env):
        if key in arm["clear_environment_exact"] or any(
                key.startswith(prefix) for prefix in arm["clear_environment_prefixes"]):
            del env[key]
    env.update(arm["environment_set"])
    return env


def arm_command(bundle, output, arm, seconds):
    runtime = Path(bundle).resolve() / "versions" / arm["name"] / "participant"
    command = [sys.executable, "-B"]
    if arm["prelude"]:
        # Only the exact frozen prelude; run.py retains its own module resolution.
        command += ["-c", arm["prelude"] + (
            "; import sys,runpy; sys.argv=sys.argv[1:]; "
            "runpy.run_path(sys.argv[0],run_name='__main__')")]
    command += [str(runtime / "pingpang/run.py"), "--input",
        str(Path(bundle).resolve() / "input/native33"), "--output",
        str(Path(output).resolve() / arm["name"]), "--solution", arm["entrypoint"],
        "--decoder", "cpu", "--timeout-sec", str(seconds)]
    return command


def validate_arm_output(folder, data_manifest):
    """Validate complete processing and official output schema, never accuracy."""
    folder = Path(folder)
    status = read(folder / "run_status.json")
    ids = data_manifest["video_ids"]
    clips = data_manifest["clips"]
    rows = status["videos"]
    if status["status"] != "ok" or [r["video_id"] for r in rows] != ids:
        raise ValueError("Arm did not complete all33 videos in frozen order")
    for rec, clip in zip(rows, clips):
        if (rec["status"] != "ok" or rec["frames"] != clip["frame_count"]
                or rec.get("cpu_fallback", False)):
            raise ValueError("Arm actual frame coverage/decoder fallback differs")
    totals = status["totals"]
    expected = dict(videos=33, ok=33, failed=0, skipped=0, cpu_fallback=0,
                    frames=data_manifest["expected_frame_count"])
    if any(totals[k] != v for k, v in expected.items()):
        raise ValueError("Arm aggregate frame coverage incomplete")
    if (status["solution_info"]["backend"] != "tensorrt_cached"
            or status["timing"]["engine_build_sec"] != 0
            or status["validation"]["n_errors"] != 0
            or status["performance"]["total_frames"] != expected["frames"]):
        raise ValueError("Cached backend/build/schema validation failed")
    for key in ("prepare_sec", "infer_sec", "total_sec"):
        value = status["timing"][key]
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError("Missing/nonfinite official timing")
    by_id = {c["video_id"]: c for c in clips}
    counts = Counter()
    with (folder / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict) or not {"video_id", "frame_id", "x", "y"} <= row.keys():
                raise ValueError("Invalid prediction object")
            vid = row["video_id"]
            if vid not in by_id:
                raise ValueError("Prediction outside frozen video scope")
            clip = by_id[vid]
            if type(row["frame_id"]) is not int or not 0 <= row["frame_id"] < clip["frame_count"]:
                raise ValueError("Prediction native frame out of bounds")
            for key, bound in (("x", clip["width"]), ("y", clip["height"])):
                value = row[key]
                if (not isinstance(value, (int, float)) or isinstance(value, bool)
                        or not math.isfinite(value) or not 0 <= value < bound):
                    raise ValueError("Prediction coordinate invalid")
            counts[vid] += 1
    number = sum(counts.values())
    if (number != totals["predictions"] or number != status["validation"]["n_lines"]
            or any(counts[r["video_id"]] != r["predictions"] for r in rows)):
        raise ValueError("Prediction file/count receipts differ")
    return dict(complete=True, videos=33, actual_frames=expected["frames"],
        predictions=number, schema_valid=True, predictions_sha256=sha(folder / "predictions.jsonl"),
        run_status_sha256=sha(folder / "run_status.json"), timing=status["timing"],
        performance=status["performance"],
        speed_scope="CPU decode diagnostic; not official GPU competition speed score")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--per-arm-seconds", type=int, default=1800)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.per_arm_seconds <= 0:
        parser.error("--per-arm-seconds must be positive")
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    report = dict(schema="fixed33_batch.v1", completed=False, execute_requested=args.execute,
        started_at_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
        model_runs_started=0, training_runs=0, scoring_runs=0, GT_read=False,
        protected33_used=args.execute, decoder="cpu", automatic_retry=False,
        arms=[], checks=[], speed_scope="CPU decode diagnostic, not official GPU speed score")
    (output / "batch.pid").write_text(str(os.getpid()) + "\n", encoding="ascii")
    try:
        helper = load_helper()
        candidates, data = load_contract(bundle)
        report["assets"] = verify_bundle(bundle, candidates, data)
        commands = {}
        for arm in candidates["arms"]:
            commands[arm["name"]] = dict(command=arm_command(bundle, output, arm, args.per_arm_seconds),
                entrypoint=arm["entrypoint"], environment_set=arm["environment_set"],
                clear_environment_exact=arm["clear_environment_exact"],
                clear_environment_prefixes=arm["clear_environment_prefixes"], prelude=arm["prelude"],
                runtime=str(bundle / "versions" / arm["name"] / "participant"),
                source_manifest_sha256=arm["source_manifest_sha256"],
                candidates_sha256=CANDIDATES_SHA)
        save(output / "commands.json", commands)
        plan = dict(arm_order=ARM_ORDER, candidates_sha256=CANDIDATES_SHA,
            data_manifest_sha256=sha(bundle / "data_manifest.json"),
            input_manifest_sha256=data["manifest_sha256"], helper_sha256=HELPER_SHA,
            engine=candidates["engine"], decoder="cpu", video_ids=data["video_ids"],
            expected=dict(videos=33, frames=data["expected_frame_count"]), runs_per_arm=1,
            per_arm_seconds=args.per_arm_seconds, process_timeout_seconds=args.per_arm_seconds + 30,
            commands_file="commands.json", protocol=candidates["protocol"])
        save(output / "plan.json", plan)
        report.update(candidates_sha256=CANDIDATES_SHA, data_manifest_sha256=plan["data_manifest_sha256"],
                      plan_sha256=sha(output / "plan.json"), commands_sha256=sha(output / "commands.json"))
        if not args.execute:
            report.update(plan_validated=True, exit_code=0)
            return 0
        if sys.platform != "linux":
            raise RuntimeError("Execution requires original Linux GPU environment")
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("Batch terminated")))
        env = environment_for(candidates["arms"][0])
        first_runtime = Path(commands[ARM_ORDER[0]]["runtime"])
        def check(cmd, name, runtime=first_runtime, check_env=env):
            log = output / "checks" / (name + ".log")
            result = helper.command(cmd, log, 120, check_env, cwd=runtime)
            report["checks"].append(dict(name=name, **result))
            save(output / "batch_receipt.json", report)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Preflight failed: " + name)
            return log
        check(["nvidia-smi", "-L"], "gpu_inventory")
        busy = check(["nvidia-smi", "--id=0", "--query-compute-apps=pid,process_name",
                      "--format=csv,noheader"], "gpu_busy")
        if busy.read_text(encoding="utf-8").strip():
            raise RuntimeError("Existing GPU0 workload; no inference launched")
        seen_environment_checks = set()
        for arm in candidates["arms"]:
            runtime = Path(commands[arm["name"]]["runtime"])
            arm_env = environment_for(arm)
            for task in ("pingpang", "basketball"):
                check([sys.executable, "-B", str(runtime / task / "integrity.py"), "--verify"],
                      arm["name"] + "_" + task + "_integrity", runtime, arm_env)
                checker = runtime / task / "scripts/check_env.py"
                identity = (task, sha(checker))
                if identity not in seen_environment_checks:
                    check([sys.executable, "-B", str(checker)], arm["name"] + "_" + task + "_environment",
                          runtime, arm_env)
                    seen_environment_checks.add(identity)
        engine = candidates["engine"]
        exact(Path(engine["server_path"]), engine["sha256"])
        for arm in candidates["arms"]:
            name = arm["name"]
            folder = output / name
            folder.mkdir()
            target = contained(folder / "trt_cache", engine["relative_cache_path"])
            target.parent.mkdir(parents=True)
            shutil.copyfile(engine["server_path"], target)
            exact(target, engine["sha256"])
            execution = dict(commands[name], decoder="cpu", input_manifest_sha256=data["manifest_sha256"],
                engine_sha256=engine["sha256"], official_timeout_seconds=args.per_arm_seconds,
                process_timeout_seconds=args.per_arm_seconds + 30,
                started_at_utc=datetime.now(timezone.utc).isoformat())
            save(folder / "execution.json", execution)
            report["model_runs_started"] += 1
            save(output / "batch_receipt.json", report)
            result = helper.command(commands[name]["command"], folder / "console.log",
                args.per_arm_seconds + 30, environment_for(arm), monitor_fallback=True,
                resource_path=folder / "resource_samples.jsonl", cwd=Path(commands[name]["runtime"]))
            entry = dict(arm=name, entrypoint=arm["entrypoint"], **result)
            report["arms"].append(entry)
            save(output / "batch_receipt.json", report)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Arm failed; retained output, no retry: " + name)
            entry["validation"] = validate_arm_output(folder, data)
            exact(target, engine["sha256"])
            save(folder / "output_validation.json", entry["validation"])
            save(output / "batch_receipt.json", report)
        # Some legacy packages unpack dependencies at runtime. Verify all frozen
        # originals and media again, without rejecting their generated files.
        report["post_assets"] = verify_bundle(bundle, candidates, data,
                                               reject_additional_files=False)
        exact(bundle / "candidates_v001.json", CANDIDATES_SHA)
        exact(bundle / "data_manifest.json", DATA_MANIFEST_SHA)
        report.update(post_runtime_hashes_verified=True, post_media_hashes_verified=True)
        report.update(completed=True, exit_code=0)
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                      wall_seconds=time.perf_counter()-start)
        save(output / "batch_receipt.json", report)
        (output / "batch.exit_code.txt").write_text(str(report.get("exit_code", 1)) + "\n", encoding="ascii")


if __name__ == "__main__":
    raise SystemExit(main())
