"""Three fixed full-video 2D arms through the original official runner."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

from public_heads_batch import (IDS, ENGINE_REL, ENGINE_SHA, MANIFEST_SHA, INDEX_SHA,
    sha, save, contained, exact, clean_environment, command, validate_arm)

ARMS = {"WINDOW": "participant.event_window_v001.solution:Solution",
        "OLD_UNION": "participant.event_union_v001.solution:Solution",
        "DENSE_UNION": "participant.dense_context_v001.union_solution:Solution"}
RECEIPTS = {"WINDOW": ("event_window_presence_location", "event_window", "presence_location"),
            "OLD_UNION": ("event_union", "event_union", "union"),
            "DENSE_UNION": ("dense_context_union", "dense_context_union", "dense_context_union")}


def verify_assets(bundle, *, allow_missing_external=False):
    inventory = json.loads((bundle / "PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    rows = inventory["files"] + inventory["external_assets"]
    names = [r["path"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate payload member")
    external = {r["path"]: r for r in inventory["external_assets"]}
    for row in rows:
        target = contained(bundle, row["path"])
        if allow_missing_external and row["path"] in external and not target.exists():
            continue
        exact(target, row["sha256"])
        if target.stat().st_size != row["bytes"]:
            raise ValueError("Payload size differs")
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()
              and "__pycache__" not in p.parts and p.name != "PAYLOAD_MANIFEST.json"}
    expected = set(names) - {name for name in external
        if allow_missing_external and not contained(bundle, name).exists()}
    if actual != expected:
        raise ValueError("Payload has missing or additional files")
    plan = json.loads((bundle / "data/full_runtime_plan.json").read_text(encoding="utf-8"))
    if (plan["arms"] != ARMS or plan["arm_order"] != list(ARMS) or plan["decoder"] != "gpu"
            or plan["expected"] != dict(videos=15, frames=2109) or plan["video_ids"] != IDS
            or plan["protected33_used"] is not False or plan["per_arm_seconds"] != 600
            or plan["launcher_seconds"] != 1800):
        raise ValueError("Fixed full-runtime scope differs")
    exact(bundle / "input/manifest.json", MANIFEST_SHA)
    exact(bundle / "data/native_index.json", INDEX_SHA)
    index = json.loads((bundle / "data/native_index.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "input/manifest.json").read_text(encoding="utf-8"))
    if ([r["video_id"] for r in index["clips"]] != IDS or [r["video_id"] for r in manifest["videos"]] != IDS
            or index["frame_count"] != 2109 or not index["not_native15_development_subset"]):
        raise ValueError("Input must be exposed official public15")
    wanted_input = {"manifest.json"}
    for clip, entry in zip(index["clips"], manifest["videos"]):
        if any(clip[a] != entry[b] for a, b in (("path", "path"), ("width", "width"),
                ("height", "height"), ("frame_count", "n_frames"))):
            raise ValueError("Public native index differs from original manifest")
        exact(contained(bundle / "input", clip["path"]), clip["media_sha256"])
        wanted_input.add(clip["path"])
    if {p.relative_to(bundle / "input").as_posix() for p in (bundle / "input").rglob("*") if p.is_file()} != wanted_input:
        raise ValueError("Input contains other videos or labels")
    return inventory, plan, index


def materialize_assets(bundle, inventory):
    for row in inventory["external_assets"]:
        source, target = Path(row["server_source"]), contained(bundle, row["path"])
        if target.exists():
            exact(target, row["sha256"])
            continue
        exact(source, row["sha256"])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        exact(target, row["sha256"])


def validate_decisions(folder, index, plan, arm):
    predicted = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    directory, info_key, mode = RECEIPTS[arm]
    receipts = folder / directory
    if {p.name for p in receipts.glob("*.json")} != {vid + ".json" for vid in IDS}:
        raise ValueError("Per-video decisions incomplete")
    for clip in index["clips"]:
        row = json.loads((receipts / (clip["video_id"] + ".json")).read_text(encoding="utf-8"))
        if (row["video_id"] != clip["video_id"] or row["decision_mode"] != mode
                or row["frame_count"] != clip["frame_count"] or row["raw_observations"] != clip["frame_count"]
                or row["selected_events"] != sum(p["video_id"] == clip["video_id"] for p in predicted)
                or row["native_clock"]["fps_estimation_used"] is not False
                or row["native_clock"]["native_pts_count"] != clip["frame_count"]
                or row["table_model_calls"] != 0 or row["lifting_model_calls"] != 0 or row["spatial_redecode"]):
            raise ValueError("Decision lifecycle/native clock/output mismatch")
        if arm == "DENSE_UNION" and (row["build_inputs_calls"] != 1
                or row["windows"] != row["full_candidates"]
                or row["old_windows"] != row["old_window_candidates"]
                or row["old_window_candidates"] > row["full_candidates"]):
            raise ValueError("Dense/old-window shared construction or membership differs")
    status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
    actual = status["solution_info"][info_key]
    if (actual["decision_mode"] != mode or actual["head_assets"] != plan["head_assets"][arm]
            or actual["table_model_loaded"] or actual["lifting_model_loaded"] or actual["spatial_redecode"]):
        raise ValueError("Wrong decision mode or weights executed")
    if arm == "DENSE_UNION" and (actual["shared_candidate_and_raw_features"] is not True
            or actual["sparse_window_membership_preserved"] is not True):
        raise ValueError("Dense union did not preserve the fixed sparse window branch")
    return dict(complete=True, videos=15, predictions=len(predicted),
                receipt_directory=directory, receipt_sha256={p.name: sha(p) for p in receipts.glob("*.json")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    report = dict(completed=False, execute_requested=args.execute, model_runs_started=0,
        started_at_utc=datetime.now(timezone.utc).isoformat(), arms=[], GT_read=False,
        protected33_used=False, training_runs=0, scoring_runs=0)
    try:
        inventory, plan, index = verify_assets(bundle, allow_missing_external=True)
        runtime = bundle / "version/participant"
        commands = {arm: [sys.executable, "-B", str(runtime / "pingpang/run.py"),
            "--input", str(bundle / "input"), "--output", str(output / arm),
            "--solution", entry, "--decoder", "gpu", "--timeout-sec", str(plan["per_arm_seconds"])]
            for arm, entry in ARMS.items()}
        save(output / "plan.json", dict(commands=commands, engine=plan["engine"],
            external_assets=inventory["external_assets"], expected=plan["expected"],
            official_checks="Both integrity and check_env once before three arms",
            timing=plan["timing"], no_automatic_retry=True))
        if not args.execute:
            report.update(plan_validated=True, exit_code=0)
            return 0
        if sys.platform != "linux":
            raise RuntimeError("Real execution requires original Linux GPU environment")
        signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt("Batch terminated")))
        materialize_assets(bundle, inventory)
        verify_assets(bundle)
        env = clean_environment()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        checks = [(["nvidia-smi", "-L"], "gpu_inventory"),
            (["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], "gpu_busy")]
        for task in ("pingpang", "basketball"):
            checks.extend([([sys.executable, "-B", str(runtime / task / "integrity.py"), "--verify"], task + "_integrity"),
                ([sys.executable, "-B", str(runtime / task / "scripts/check_env.py")], task + "_environment")])
        for cmd, name in checks:
            result = command(cmd, output / "checks" / (name + ".log"), 120, env, cwd=runtime)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Official preflight failed: " + name)
            if name == "gpu_busy" and (output / "checks/gpu_busy.log").read_text(encoding="utf-8").strip():
                raise RuntimeError("Existing GPU workload; no inference launched")
        engine = Path(plan["engine"]["server_path"])
        exact(engine, ENGINE_SHA)
        for arm in ARMS:
            folder = output / arm
            target = folder / "trt_cache" / ENGINE_REL
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(engine, target)
            exact(target, ENGINE_SHA)
            report["model_runs_started"] += 1
            save(output / "batch_receipt.json", report)
            result = command(commands[arm], folder / "console.log", plan["per_arm_seconds"], env,
                monitor_fallback=True, resource_path=folder / "resource_samples.jsonl", cwd=runtime)
            report["arms"].append(dict(arm=arm, **result))
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError(arm + " failed; preserve outputs and stop")
            status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
            validate_arm(status, index)
            result.update(timing=status["timing"], performance=status["performance"],
                predictions_sha256=sha(folder / "predictions.jsonl"), run_status_sha256=sha(folder / "run_status.json"),
                decision_validation=validate_decisions(folder, index, plan, arm))
            save(folder / "arm_receipt.json", dict(arm=arm, completed=True, **result))
            report["arms"][-1] = dict(arm=arm, completed=True, **result)
        verify_assets(bundle)
        report.update(completed=True, exit_code=0)
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), batch_wall_seconds=time.perf_counter()-begin)
        save(output / "batch_receipt.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
