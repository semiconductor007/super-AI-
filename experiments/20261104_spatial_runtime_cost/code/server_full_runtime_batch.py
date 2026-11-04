"""Four frozen public15 full-runtime arms; no server work without --execute."""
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

ARMS = {"P1": "participant.p1_pts_parallel:Solution",
        "SPATIAL_PARENT": "participant.event_expert_fusion_v001.solution:Solution",
        "SPATIAL_FAST": "participant.event_runtime_fast_v001.spatial_solution:Solution",
        "TRAJECTORY": "participant.event_runtime_fast_v001.trajectory_solution:Solution"}
FROZEN_PARENT = "/mnt/storage/experiments/20261104_event_expert_fusion/server_batches/public15_v001/bundle"


def verify_assets(bundle, *, allow_missing_external=False):
    inventory = json.loads((bundle / "PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    rows = inventory["files"] + inventory["external_assets"]
    names = [r["path"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate payload member")
    external = {r["path"]: r for r in inventory["external_assets"]}
    if not set(external) <= set(names):
        raise ValueError("Unknown external asset")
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
    if (plan["arms"] != ARMS or plan["arm_order"] != list(ARMS) or
            plan["decoder"] != "gpu" or plan["expected"] != dict(videos=15, frames=2109) or
            plan["video_ids"] != IDS or plan["protected33_used"] is not False or
            plan["frozen_parent"]["server_bundle"] != FROZEN_PARENT or
            plan["per_arm_seconds"] != 600 or plan["launcher_seconds"] != 1800):
        raise ValueError("Fixed full-runtime scope differs")
    exact(bundle / "data/spatial_parent_manifest.json", plan["frozen_parent"]["manifest_sha256"])
    exact(bundle / "input/manifest.json", MANIFEST_SHA)
    exact(bundle / "data/native_index.json", INDEX_SHA)
    index = json.loads((bundle / "data/native_index.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "input/manifest.json").read_text(encoding="utf-8"))
    if ([r["video_id"] for r in index["clips"]] != IDS or
            [r["video_id"] for r in manifest["videos"]] != IDS or
            index["frame_count"] != 2109 or not index["not_native15_development_subset"]):
        raise ValueError("Input must be exposed official public15, not native development videos")
    wanted_input = {"manifest.json"}
    for clip, entry in zip(index["clips"], manifest["videos"]):
        if any(clip[a] != entry[b] for a, b in (("path", "path"), ("width", "width"),
                ("height", "height"), ("frame_count", "n_frames"))):
            raise ValueError("Public native index differs from original manifest")
        exact(contained(bundle / "input", clip["path"]), clip["media_sha256"])
        wanted_input.add(clip["path"])
    actual_input = {p.relative_to(bundle / "input").as_posix()
                    for p in (bundle / "input").rglob("*") if p.is_file()}
    if actual_input != wanted_input:
        raise ValueError("Input contains other videos or labels")
    return inventory, plan, index


def materialize_assets(bundle, inventory):
    """Copy only four named existing weights; never search for replacements."""
    for row in inventory["external_assets"]:
        source, target = Path(row["server_source"]), contained(bundle, row["path"])
        if target.exists():
            exact(target, row["sha256"])
            continue
        exact(source, row["sha256"])
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        exact(target, row["sha256"])


def verify_frozen_parent(bundle, plan):
    """SPATIAL_PARENT executes the previous server snapshot, not current code."""
    parent = Path(FROZEN_PARENT)
    exact(parent / "PAYLOAD_MANIFEST.json", plan["frozen_parent"]["manifest_sha256"])
    inventory = json.loads((bundle / "data/spatial_parent_manifest.json").read_text(encoding="utf-8"))
    rows = [row for row in inventory["files"] + inventory["external_assets"]
            if row["path"].startswith("version/participant/")]
    if len(rows) != plan["frozen_parent"]["runtime_files"]:
        raise ValueError("Frozen parent runtime inventory differs")
    for row in rows:
        path = contained(parent, row["path"])
        exact(path, row["sha256"])
        if path.stat().st_size != row["bytes"]:
            raise ValueError("Frozen parent runtime size differs: " + row["path"])
    return dict(runtime=str(parent / "version/participant"), verified_files=len(rows),
        manifest_sha256=plan["frozen_parent"]["manifest_sha256"])


def validate_spatial(folder, index, plan):
    predicted = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    receipts = folder / "event_expert_fusion"
    if {p.name for p in receipts.glob("*.json")} != {vid + ".json" for vid in IDS}:
        raise ValueError("Spatial per-video receipts incomplete")
    for clip in index["clips"]:
        row = json.loads((receipts / (clip["video_id"] + ".json")).read_text(encoding="utf-8"))
        if (row["video_id"] != clip["video_id"] or row["decision_mode"] != "spatial" or
                row["frame_count"] != clip["frame_count"] or row["raw_observations"] != clip["frame_count"] or
                ("media_sha256" in row and row["media_sha256"] != clip["media_sha256"]) or
                row["selected_events"] != sum(p["video_id"] == clip["video_id"] for p in predicted) or
                row["native_clock"]["fps_estimation_used"] is not False or
                row["native_clock"]["native_pts_count"] != clip["frame_count"]):
            raise ValueError("Spatial lifecycle/clock/output identity differs")
    status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
    actual = status["solution_info"]["event_expert_fusion"]
    if actual["decision_mode"] != "spatial" or actual["head_assets"] != plan["head_assets"]:
        raise ValueError("Wrong event decision mode or weights executed")
    return dict(complete=True, videos=15, predictions=len(predicted),
                receipt_sha256={p.name: sha(p) for p in receipts.glob("*.json")})


def validate_trajectory(folder, index, plan):
    predicted = [json.loads(line) for line in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if line]
    receipts = folder / "event_runtime_fast_trajectory"
    if {p.name for p in receipts.glob("*.json")} != {vid + ".json" for vid in IDS}:
        raise ValueError("Trajectory receipts incomplete")
    for clip in index["clips"]:
        row = json.loads((receipts / (clip["video_id"] + ".json")).read_text(encoding="utf-8"))
        if (row["video_id"] != clip["video_id"] or row["decision_mode"] != "trajectory" or
                row["frame_count"] != clip["frame_count"] or row["raw_observations"] != clip["frame_count"] or
                row["selected_events"] != sum(p["video_id"] == clip["video_id"] for p in predicted) or
                row["native_clock"]["fps_estimation_used"] is not False or
                row["native_clock"]["native_pts_count"] != clip["frame_count"] or
                row["table_model_calls"] != 0 or row["lifting_model_calls"] != 0 or row["spatial_redecode"]):
            raise ValueError("Trajectory lifecycle/clock/output identity differs")
    status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
    info = status["solution_info"]["event_runtime_fast"]
    if (info["decision_mode"] != "trajectory" or info["head_assets"] != plan["trajectory_head_assets"] or
            info["table_model_loaded"] or info["lifting_model_loaded"] or info["spatial_redecode"]):
        raise ValueError("Wrong trajectory mode or weights executed")
    return dict(complete=True, videos=15, predictions=len(predicted),
                receipt_sha256={p.name: sha(p) for p in receipts.glob("*.json")})


def compare_spatial_runs(output):
    """Record actual cross-run differences; differences are not auto-retried."""
    def read_predictions(arm):
        path = output / arm / "predictions.jsonl"
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    before, after = read_predictions("SPATIAL_PARENT"), read_predictions("SPATIAL_FAST")
    def key(row):
        return row["video_id"], row["frame_id"]
    b, a = {key(row): row for row in before}, {key(row): row for row in after}
    common = sorted(set(b) & set(a))
    xy_changes = [dict(video_id=k[0], frame_id=k[1], before=[b[k]["x"], b[k]["y"]],
        after=[a[k]["x"], a[k]["y"]], dx=a[k]["x"]-b[k]["x"], dy=a[k]["y"]-b[k]["y"])
        for k in common if any(a[k][n] != b[k][n] for n in ("x", "y"))]
    videos = []
    for vid in IDS:
        path = Path("event_expert_fusion") / (vid + ".json")
        old = json.loads((output / "SPATIAL_PARENT" / path).read_text(encoding="utf-8"))
        fast = json.loads((output / "SPATIAL_FAST" / path).read_text(encoding="utf-8"))
        numeric, structural = [], []
        def differences(left, right, name="reference"):
            if type(left) in (int, float) and type(right) in (int, float):
                if left != right:
                    numeric.append(dict(path=name, before=left, after=right, absolute_difference=abs(left-right)))
            elif isinstance(left, dict) and isinstance(right, dict):
                for field in sorted(set(left) | set(right)):
                    if field not in left or field not in right:
                        structural.append(dict(path=name+"."+field, before=left.get(field), after=right.get(field)))
                    else:
                        differences(left[field], right[field], name+"."+field)
            elif isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
                for i, (x, y) in enumerate(zip(left, right)):
                    differences(x, y, name+f"[{i}]")
            elif left != right:
                structural.append(dict(path=name, before=left, after=right))
        differences(old["reference"], fast["reference"])
        videos.append(dict(video_id=vid, reference_exact=old["reference"] == fast["reference"],
            reference_numeric_changes=numeric, reference_structural_changes=structural,
            max_reference_numeric_difference=max((r["absolute_difference"] for r in numeric), default=0),
            spatial_disposition_counts_equal=old["spatial_dispositions"] == fast["spatial_dispositions"],
            before_dispositions=old["spatial_dispositions"], after_dispositions=fast["spatial_dispositions"],
            before_counts={k: old[k] for k in ("dense_spatial_centers", "full_candidates", "selected_events")},
            after_counts={k: fast[k] for k in ("dense_spatial_centers", "full_candidates", "selected_events")}))
    return dict(parent_predictions=len(before), fast_predictions=len(after),
        same_frame_keys=set(a) == set(b), same_frame_order=[key(r) for r in before] == [key(r) for r in after],
        same_selected_frame_xy=set(a) == set(b) and not xy_changes,
        removed_frames=[list(k) for k in sorted(set(b)-set(a))], added_frames=[list(k) for k in sorted(set(a)-set(b))],
        xy_changes=xy_changes, per_video=videos,
        interpretation="Measured cross-run identity. Numerical differences retained; ball detector drift can confound equivalence. No automatic retry or threshold adjustment.",
        pixel_digest_compared=False, full_3d_arrays_saved=False,
        window_status_scope="Per-video disposition counts from existing receipts, not per-window array identity")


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
        runtimes = {arm: Path(FROZEN_PARENT) / "version/participant" if arm == "SPATIAL_PARENT" else runtime for arm in ARMS}
        commands = {arm: [sys.executable, "-B", str(runtimes[arm] / "pingpang/run.py"),
            "--input", str(bundle / "input"), "--output", str(output / arm),
            "--solution", entry, "--decoder", "gpu", "--timeout-sec", str(plan["per_arm_seconds"])]
            for arm, entry in ARMS.items()}
        save(output / "plan.json", dict(commands=commands, engine=plan["engine"],
            external_assets=inventory["external_assets"], expected=plan["expected"],
            official_checks="Both integrity and check_env once before four arms",
            timing=plan["timing"], no_automatic_retry=True))
        if not args.execute:
            report.update(plan_validated=True, exit_code=0)
            return 0
        if sys.platform != "linux":
            raise RuntimeError("Real execution requires the original Linux GPU environment")
        signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt("Batch terminated")))
        materialize_assets(bundle, inventory)
        verify_assets(bundle)
        report["frozen_parent_before"] = verify_frozen_parent(bundle, plan)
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
                monitor_fallback=True, resource_path=folder / "resource_samples.jsonl", cwd=runtimes[arm])
            report["arms"].append(dict(arm=arm, **result))
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError(arm + " failed; preserve outputs and stop")
            status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
            validate_arm(status, index)
            result.update(timing=status["timing"], performance=status["performance"],
                predictions_sha256=sha(folder / "predictions.jsonl"), run_status_sha256=sha(folder / "run_status.json"))
            if arm in ("SPATIAL_PARENT", "SPATIAL_FAST"):
                result["spatial_validation"] = validate_spatial(folder, index, plan)
            elif arm == "TRAJECTORY":
                result["trajectory_validation"] = validate_trajectory(folder, index, plan)
            save(folder / "arm_receipt.json", dict(arm=arm, completed=True, **result))
            report["arms"][-1] = dict(arm=arm, completed=True, **result)
        verify_assets(bundle)
        report["frozen_parent_after"] = verify_frozen_parent(bundle, plan)
        save(output / "spatial_identity_comparison.json", compare_spatial_runs(output))
        report.update(completed=True, exit_code=0)
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),
                      batch_wall_seconds=time.perf_counter()-begin)
        save(output / "batch_receipt.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
