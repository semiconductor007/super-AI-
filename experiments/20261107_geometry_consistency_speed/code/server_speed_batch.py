"""Frozen streaming-3D vs table CPU optimization; four runs, no inference without --execute.
Adapted narrowly from 20261106_streaming_3d_restore/code/server_batch.py.
"""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

from public_heads_batch import (ENGINE_REL, ENGINE_SHA, sha, save, contained,
    exact, clean_environment, command)

ARMS = {"STREAMING_3D": "participant.streaming_3d_v001.solution:Solution",
        "TABLE_FAST": "participant.table_fast_v001.solution:Solution"}
MODES = {"STREAMING_3D": "streaming_3d", "TABLE_FAST": "table_fast"}
PUBLIC_IDS = ["v000001", "v000010", "v000019", "v000028", "v000037", "v000038",
              "v000047", "v000057", "v000066", "v000075", "v000085", "v000094",
              "v000095", "v000106", "v000117"]
FIXED_IDS = ["00_001", "01_001", "05_001", "06_001", "10_001", "13_001", "17_001", "19_001", "21_001", "22_001"]
SCOPES = {
    "public15": dict(decoder="gpu", video_ids=PUBLIC_IDS, expected=dict(videos=15, frames=2109)),
    "fixed10_cpu": dict(decoder="cpu", video_ids=FIXED_IDS, expected=dict(videos=10, frames=3080)),
}
TABLE_SHA = "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df"
LIFTING_SHA = "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77"
PRELUDE = ("import sys,json,runpy; from pathlib import Path; import torch,cv2; "
    "torch.set_num_threads(2); torch.set_num_interop_threads(1); cv2.setNumThreads(1); "
    "out=Path(sys.argv[sys.argv.index('--output')+1]); "
    "(out/'runtime_threads.json').write_text(json.dumps(dict(torch_threads=torch.get_num_threads(),"
    "torch_interop_threads=torch.get_num_interop_threads(),opencv_threads=cv2.getNumThreads()))+'\\n'); "
    "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s]


def validate_protocol(protocol):
    resources = protocol["execution"]
    scopes = [dict(name=name, videos=spec["expected"]["videos"], frames=spec["expected"]["frames"],
                   decoder="official " + spec["decoder"].upper(), arms=list(ARMS))
              for name, spec in SCOPES.items()]
    if (protocol["entries"] != ARMS or protocol["server_batch"]["scopes_in_order"] != scopes
            or protocol["data_policy"]["new_training_runs"] != 0
            or resources["registration_workers"] != 16 or resources["lifting_batch_size"] != 16
            or resources["opencv_threads"] != 1 or resources["torch_threads"] != 2
            or resources["pixel_sha_in_hot_path"] or protocol["event_policy"]["minimum_separation_seconds"] != .08):
        raise ValueError("Protocol differs from the fixed runtime and batch")


def verify_assets(bundle, *, allow_missing_external=False):
    inventory = read(bundle / "PAYLOAD_MANIFEST.json")
    rows = inventory["files"] + inventory["external_assets"]
    names = [r["path"] for r in rows]
    external = {r["path"]: r for r in inventory["external_assets"]}
    if len(names) != len(set(names)):
        raise ValueError("Duplicate payload member")
    missing = set()
    for row in rows:
        target = contained(bundle, row["path"])
        if allow_missing_external and row["path"] in external and not target.exists():
            missing.add(row["path"])
            continue
        exact(target, row["sha256"])
        if target.stat().st_size != row["bytes"]:
            raise ValueError("Payload size differs: " + row["path"])
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()
              and "__pycache__" not in p.parts and p.name != "PAYLOAD_MANIFEST.json"}
    if actual != set(names) - missing:
        raise ValueError("Payload missing or extra files")
    plan = read(bundle / "data/full_runtime_plan.json")
    if (plan["arms"] != ARMS or plan["arm_order"] != list(ARMS) or plan["scopes"] != SCOPES
            or plan["scope_order"] != list(SCOPES) or plan["per_arm_seconds"] != 600
            or plan["launcher_seconds"] != 1800 or plan["model_runs"] != 4
            or plan["training_runs"] or plan["scoring_runs"] or plan["GT_read"]
            or plan["protected33_used"] or plan["runs_per_arm_per_scope"] != 1
            or plan["public_assets"] != dict(table=TABLE_SHA, lifting=LIFTING_SHA)
            or plan["engine"]["sha256"] != ENGINE_SHA or plan["engine"]["relative_cache_path"] != ENGINE_REL):
        raise ValueError("Frozen four-run scope differs")
    exact(bundle / "data/protocol.json", plan["protocol_sha256"])
    protocol = read(bundle / "data/protocol.json")
    validate_protocol(protocol)
    original_protocol = read(bundle / "data/frozen_parent_protocol.json")
    if any(protocol[k] != original_protocol[k] for k in ("event_policy", "execution")):
        raise ValueError("11/06 event nomination, fusion or spatial protocol changed")
    exact(bundle / "data/local_checks.json", plan["local_checks_sha256"])
    if not read(bundle / "data/local_checks.json")["passed"]:
        raise ValueError("Local checks not passed")
    source_hashes = {r["path"]: r["sha256"] for r in rows
        if r["path"].startswith("version/participant/pingpang/participant/table_fast_v001/")}
    if source_hashes != plan["candidate_source_sha256"]:
        raise ValueError("Candidate identity differs from frozen plan")
    frozen_parent = read(bundle / "data/frozen_parent_identity.json")
    indexed = {r["path"]: r["sha256"] for r in rows}
    if any(indexed.get(name) != digest for name, digest in frozen_parent["runtime_source_sha256"].items()):
        raise ValueError("Frozen 11/06 parent or official runtime changed")
    if plan["frozen_parent_payload_manifest_sha256"] != frozen_parent["payload_manifest_sha256"]:
        raise ValueError("Frozen parent payload identity differs")
    check = read(bundle / "data/local_checks.json")
    prefix = "version/participant/pingpang/participant/table_fast_v001/"
    if check["candidate_source_sha256"] != {name.removeprefix(prefix): digest for name, digest in source_hashes.items()}:
        raise ValueError("Local checks did not seal candidate source")
    if not plan["comparison"]["exact_semantics_required"] or plan["comparison"]["numeric_tolerance"] != 0:
        raise ValueError("Comparison cannot silently relax numeric equality")
    allowed = set(read(bundle / "data/development_videos.json")["video_ids"])
    if len(allowed) != 121 or not set(FIXED_IDS) <= allowed:
        raise ValueError("Fixed ten outside allowed development scope")
    indices = {}
    for scope, spec in SCOPES.items():
        index = read(bundle / "data" / (scope + "_native_index.json"))
        manifest = read(bundle / "inputs" / scope / "manifest.json")
        clips, videos = index["clips"], manifest["videos"]
        if ([r["video_id"] for r in clips] != spec["video_ids"]
                or [r["video_id"] for r in videos] != spec["video_ids"]
                or len(clips) != spec["expected"]["videos"]
                or sum(r["frame_count"] for r in clips) != spec["expected"]["frames"]):
            raise ValueError("Fixed input order/coverage differs: " + scope)
        wanted = {"manifest.json"}
        for clip, entry in zip(clips, videos):
            if any(clip[a] != entry[b] for a, b in (("path", "path"), ("width", "width"),
                    ("height", "height"), ("frame_count", "n_frames"))):
                raise ValueError("Native index/manifest mismatch")
            pts = clip["pts_seconds"]
            if len(pts) != clip["frame_count"] or any(not math.isfinite(t) for t in pts) or any(b <= a for a, b in zip(pts, pts[1:])):
                raise ValueError("Native PTS invalid")
            name = "inputs/" + scope + "/" + clip["path"]
            if name not in missing:
                exact(contained(bundle, name), clip["media_sha256"])
                wanted.add(clip["path"])
            elif external[name]["sha256"] != clip["media_sha256"]:
                raise ValueError("External media and index identity differ")
        actual_input = {p.relative_to(bundle / "inputs" / scope).as_posix()
                       for p in (bundle / "inputs" / scope).rglob("*") if p.is_file()}
        if actual_input != wanted:
            raise ValueError("Input contains missing/additional videos or labels")
        indices[scope] = index
    return inventory, plan, indices


def materialize_assets(bundle, inventory):
    # Existing uploaded media/models are copied into this isolated runtime only.
    for row in inventory["external_assets"]:
        target = contained(bundle, row["path"])
        if not target.exists():
            source = Path(row["server_source"])
            exact(source, row["sha256"])
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        exact(target, row["sha256"])


def validate_arm(status, index, spec):
    if status["status"] != "ok" or [r["video_id"] for r in status["videos"]] != spec["video_ids"]:
        raise ValueError("Arm did not complete fixed videos in manifest order")
    for row, clip in zip(status["videos"], index["clips"]):
        if row["status"] != "ok" or row["frames"] != clip["frame_count"] or row.get("cpu_fallback", False):
            raise ValueError("Frame coverage or CPU fallback differs")
    expected = dict(videos=spec["expected"]["videos"], ok=spec["expected"]["videos"],
                    failed=0, skipped=0, cpu_fallback=0, frames=spec["expected"]["frames"])
    if any(status["totals"][k] != v for k, v in expected.items()):
        raise ValueError("Arm totals incomplete")
    if (status["solution_info"]["backend"] != "tensorrt_cached" or status["timing"]["engine_build_sec"] != 0
            or status["validation"]["n_errors"] != 0 or status["performance"]["total_frames"] != expected["frames"]):
        raise ValueError("Official cached backend/build/schema gate failed")


def validate_decisions(folder, index, plan, arm):
    predicted = lines(folder / "predictions.jsonl")
    mode_key = MODES[arm]
    directory = folder / mode_key
    ids = [r["video_id"] for r in index["clips"]]
    wanted = {vid + ".json" for vid in ids}
    wanted |= {vid + "_evidence.json" for vid in ids}
    if {p.name for p in directory.glob("*.json")} != wanted:
        raise ValueError("Per-video decision inventory incomplete")
    totals = dict(reference_model_calls=0, inferred_windows=0, unavailable_windows=0,
                  registration_attempts=0, registration_accepted=0, three_d_events=0,
                  exact_2d_fallback_videos=0)
    for clip in index["clips"]:
        row = read(directory / (clip["video_id"] + ".json"))
        if (row["video_id"] != clip["video_id"] or row["decision_mode"] != mode_key
                or row["frame_count"] != clip["frame_count"] or row["raw_observations"] != clip["frame_count"]
                or row["selected_events"] != sum(p["video_id"] == clip["video_id"] for p in predicted)
                or row["native_clock"]["fps_estimation_used"] is not False
                or row["native_clock"]["native_pts_count"] != clip["frame_count"] or row["spatial_redecode"]):
            raise ValueError("Decision lifecycle/native clock/output mismatch")
        evidence = read(directory / (clip["video_id"] + "_evidence.json"))
        counts, resources = evidence["counts"], evidence["resource_policy"]
        stream, models = evidence["stream_metrics"], row["public_models"]
        if (row["status"] != "ok" or evidence["schema"] != "reference_native_evidence.video.v1"
                or evidence["video_id"] != clip["video_id"] or evidence["reference_policy"] != "repair"
                or evidence["meta"]["media_sha256"] != clip["media_sha256"]
                or evidence["meta"]["frame_count"] != clip["frame_count"]
                or evidence["image_identity"]["frame_count"] != clip["frame_count"]
                or evidence["image_identity"]["pixel_audit_enabled"]
                or evidence["image_identity"]["rgb_sequence_sha256"] is not None
                or row["spatial_resources"] != resources or row["reference"] != evidence["reference"]):
            raise ValueError("Full spatial evidence identity differs")
        if (resources["registration_workers"] != 16 or resources["retain_all_rgb"]
                or resources["additional_decode_passes"] != 0
                or resources["rgb_source"] != "official native frame callback"
                or not resources["per_video_caches_released"]
                or not 0 <= resources["retained_reference_rgb_frames"] <= 5
                or stream["workers"] != 16 or stream["pending_limit"] != 32
                or not 0 <= stream["maximum_pending"] <= 32
                or not 0 <= stream["maximum_live_threads"] <= 16 or not stream["worker_threads_joined"]):
            raise ValueError("Streaming bounds, single RGB stream or cleanup differs")
        windows, registration = evidence["windows"], evidence["registration"]
        if (counts["candidates"] != len(windows)
                or counts["inferred_windows"] != sum(w["status"] == "inferred" for w in windows)
                or counts["unavailable_windows"] != sum(w["status"] == "unavailable" for w in windows)
                or counts["candidates"] != counts["inferred_windows"] + counts["unavailable_windows"]
                or counts["reference_model_calls"] != len(evidence["reference"]["attempts"])
                or counts["registration_attempts"] != sum(r["status"] != "not_attempted" for r in registration)
                or counts["registration_accepted"] != sum(r["status"] == "accepted" for r in registration)):
            raise ValueError("Window/registration evidence accounting differs")
        if (models["table_sha256"] != TABLE_SHA or models["lifting_sha256"] != LIFTING_SHA
                or models["batch_size"] != 16 or not models["strict_load"]
                or models["pretrained_backbone_download"] or models["warmup_calls"]):
            raise ValueError("Public spatial model identity differs")
        calls = models["counts"]
        for key in ("table_model_attempts", "table_model_completed"):
            if calls[key] != counts["reference_model_calls"]:
                raise ValueError("Table calls not accounted for")
        for key in ("lifting_windows_attempted", "lifting_windows_completed"):
            if calls[key] != counts["inferred_windows"]:
                raise ValueError("Lifting windows not accounted for")
        for key in ("lifting_model_attempts", "lifting_model_completed"):
            if calls[key] != math.ceil(counts["inferred_windows"] / 16):
                raise ValueError("Lifting calls not accounted for")
        pts = clip["pts_seconds"]
        for reg in registration:
            fid = reg["frame_id"]
            if type(fid) is not int or not 0 <= fid < clip["frame_count"] or abs(reg["pts_seconds"] - pts[fid]) > 1e-9:
                raise ValueError("Registration lost native frame/PTS identity")
        for window in windows:
            for frames, times in ((window["axis_frame_ids"], window["axis_pts_seconds"]),
                                  (window["native_frames"], window["actual_times_seconds"])):
                if (len(frames) != len(times) or frames != sorted(set(frames))
                        or any(type(f) is not int or not 0 <= f < clip["frame_count"] for f in frames)
                        or any(abs(t - pts[f]) > 1e-9 for f, t in zip(frames, times))):
                    raise ValueError("Spatial window lost native frame/PTS identity")
            if window["status"] == "inferred" and (not window["model_available"]
                    or len(window["raw_xyz_m"]) != len(window["native_frames"])
                    or any(len(point) != 3 or any(not math.isfinite(v) for v in point) for point in window["raw_xyz_m"])):
                raise ValueError("Inferred window is incomplete or nonfinite")
        keys = ("frame_id", "x", "y")
        observed = [{k: p[k] for k in keys} for p in predicted if p["video_id"] == clip["video_id"]]
        if observed != [{k: p[k] for k in keys} for p in row["selected"]]:
            raise ValueError("Final selected receipt differs from official output")
        baseline = [{k: p[k] for k in keys} for p in row["two_d_events"]]
        fallback = row["fusion_diagnostics"]["exact_2d_fallback"]
        if not row["three_d_events"] and (not fallback or observed != baseline):
            raise ValueError("Unavailable 3D failed exact complete 2D fallback")
        for event in row["selected"] + row["three_d_events"]:
            fid = event["frame_id"]
            if type(fid) is not int or not 0 <= fid < len(pts) or abs(event["pts_seconds"] - pts[fid]) > 1e-9:
                raise ValueError("Selected event lost native frame/PTS identity")
        for key in ("reference_model_calls", "inferred_windows", "unavailable_windows",
                    "registration_attempts", "registration_accepted"):
            totals[key] += counts[key]
        totals["three_d_events"] += len(row["three_d_events"])
        totals["exact_2d_fallback_videos"] += int(fallback)
    info = read(folder / "run_status.json")["solution_info"][mode_key]
    if info["decision_mode"] != mode_key or info["head_assets"] != plan["head_assets"] or info["spatial_redecode"]:
        raise ValueError("Wrong executed decision mode/2D assets")
    if (not info["table_model_loaded"] or not info["lifting_model_loaded"]
            or info["public_models"]["table_sha256"] != TABLE_SHA
            or info["public_models"]["lifting_sha256"] != LIFTING_SHA
            or info["registration_workers"] != 16 or info["reference_policy"] != "repair"):
        raise ValueError("Candidate spatial configuration differs")
    if read(folder / "runtime_threads.json") != dict(torch_threads=2, torch_interop_threads=1, opencv_threads=1):
        raise ValueError("Shared process thread setup differs")
    if arm == "TABLE_FAST" and info["public_models"].get("table_cpu_implementation") != "table_fast_v001":
        raise ValueError("Fast table implementation was not executed")
    return dict(complete=True, videos=len(ids), predictions=len(predicted), receipt_directory=mode_key,
                receipt_sha256={p.name: sha(p) for p in directory.glob("*.json")}, **totals)



# Performance fields have different values by design. PTS, support durations,
# separation thresholds and gap durations remain semantic and are NOT excluded.
TIMING_KEYS = {"timing_seconds", "spatial_timing_seconds", "event_decision_seconds",
    "spatial_finish_seconds", "fusion_seconds", "video_wall_seconds", "model_load_seconds",
    "pts_index_seconds", "pts_parallel_attempt_seconds"}
IMPLEMENTATION_KEYS = {"decision_mode", "table_cpu_implementation", "table_preprocess", "table_decode"}
SCHEDULE_COST_KEYS = {"maximum_pending", "maximum_live_threads", "threads_created", "worker_sum_sec",
    "reference_features_sec", "finish_wait_sec", "registration_lifetime_sec",
    "first_submit_after_reference_sec", "last_complete_after_reference_sec"}


def semantic_view(value):
    if isinstance(value, dict):
        return {k: ({name: semantic_view(item) for name, item in v.items() if name not in SCHEDULE_COST_KEYS}
                    if k == "stream_metrics" else semantic_view(v)) for k, v in value.items()
                if k not in TIMING_KEYS | IMPLEMENTATION_KEYS}
    if isinstance(value, list):
        return [semantic_view(v) for v in value]
    return value


def compare_values(left, right):
    """Exact comparison, plus uncensored numeric counts/maxima; no tolerance gate."""
    stats = dict(exact=True, discrete_differences=0, numeric_differences=0,
                 numeric_fields={}, discrete_examples=[])
    def walk(a, b, path, group):
        if isinstance(a, dict) and isinstance(b, dict):
            if set(a) != set(b):
                discrete(path, sorted(a), sorted(b))
            for key in sorted(set(a) & set(b)):
                walk(a[key], b[key], path + "/" + key, group + "/" + key)
        elif isinstance(a, list) and isinstance(b, list):
            if len(a) != len(b):
                discrete(path + "/length", len(a), len(b))
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, path + "/" + str(i), group + "/[]")
        elif type(a) in (int, float) and type(b) in (int, float) and a != b:
            delta = abs(a - b)
            row = stats["numeric_fields"].setdefault(group, dict(count=0, max_abs=0.0,
                max_relative=0.0, first=dict(path=path, original=a, fast=b)))
            row["count"] += 1
            row["max_abs"] = max(row["max_abs"], delta)
            row["max_relative"] = max(row["max_relative"], delta / max(abs(a), abs(b), 1e-300))
            stats["numeric_differences"] += 1
            stats["exact"] = False
            if type(a) is int or type(b) is int:
                discrete(path, a, b)
        elif type(a) is not type(b) or a != b:
            discrete(path, a, b)
    def discrete(path, a, b):
        stats["discrete_differences"] += 1
        stats["exact"] = False
        if len(stats["discrete_examples"]) < 100:
            stats["discrete_examples"].append(dict(path=path, original=a, fast=b))
    walk(left, right, "", "")
    return stats


def compare_scope(scope, index):
    folders = {arm: scope / arm for arm in ARMS}
    predictions = {arm: lines(folder / "predictions.jsonl") for arm, folder in folders.items()}
    rows = []
    for clip in index["clips"]:
        vid = clip["video_id"]
        decisions = {arm: read(folder / MODES[arm] / (vid + ".json")) for arm, folder in folders.items()}
        evidence = {arm: read(folder / MODES[arm] / (vid + "_evidence.json")) for arm, folder in folders.items()}
        original, fast = evidence["STREAMING_3D"], evidence["TABLE_FAST"]
        d0, d1 = decisions["STREAMING_3D"], decisions["TABLE_FAST"]
        rows.append(dict(video_id=vid,
            predictions=compare_values([p for p in predictions["STREAMING_3D"] if p["video_id"] == vid],
                                       [p for p in predictions["TABLE_FAST"] if p["video_id"] == vid]),
            decisions=compare_values(semantic_view(d0), semantic_view(d1)),
            spatial_evidence=compare_values(semantic_view(original), semantic_view(fast)),
            final_frame_xy_exact=[(e["frame_id"],e["x"],e["y"]) for e in d0["selected"]]
                == [(e["frame_id"],e["x"],e["y"]) for e in d1["selected"]],
            complete_two_d_events_exact=d0["two_d_events"] == d1["two_d_events"],
            model_call_counts_exact=d0["public_models"]["counts"] == d1["public_models"]["counts"],
            per_arm_runtime={arm: dict(public_models=d["public_models"],
                spatial_timing_seconds=d["spatial_timing_seconds"],
                spatial_resources=d["spatial_resources"], stream_metrics=evidence[arm]["stream_metrics"],
                event_decision_seconds=d["event_decision_seconds"],
                video_wall_seconds=d["video_wall_seconds"]) for arm, d in decisions.items()}))
    exact_semantics = all(all(row[key]["exact"] for key in ("predictions", "decisions", "spatial_evidence")) for row in rows)
    return dict(schema="table_speed_equivalence.v1", completed=True, videos=rows,
        exact_semantic_equivalence=exact_semantics,
        final_frame_xy_exact=all(r["final_frame_xy_exact"] for r in rows),
        complete_two_d_events_exact=all(r["complete_two_d_events_exact"] for r in rows),
        model_call_counts_exact=all(r["model_call_counts_exact"] for r in rows),
        numeric_tolerance=0, thresholds_relaxed=False,
        conclusion="exact_semantics" if exact_semantics else "differences_present_do_not_claim_equivalence",
        differences_do_not_trigger_retraining_or_retries=True,
        excluded_from_semantic_equality=sorted(TIMING_KEYS | IMPLEMENTATION_KEYS),
        scheduling_cost_fields_excluded=sorted(SCHEDULE_COST_KEYS),
        stream_metrics_note="Bounded scheduling/lifecycle validated separately; variable queue/thread timings retained as resource evidence",
        arm_runtime={arm: read(folder / "arm_receipt.json") for arm, folder in folders.items()},
        comparison_limit="One fixed-order pair per decoder; no repeatability or hidden-score claim")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    report = dict(completed=False, execute_requested=args.execute, model_runs_started=0, pid=os.getpid(),
        started_at_utc=datetime.now(timezone.utc).isoformat(), arms=[], GT_read=False,
        protected33_used=False, training_runs=0, scoring_runs=0)
    try:
        inventory, plan, indices = verify_assets(bundle, allow_missing_external=True)
        runtime = bundle / "version/participant"
        commands = {scope: {arm: [sys.executable, "-B", "-c", PRELUDE, str(runtime / "pingpang/run.py"),
            "--input", str(bundle / "inputs" / scope), "--output", str(output / scope / arm),
            "--solution", entry, "--decoder", spec["decoder"], "--timeout-sec", str(plan["per_arm_seconds"])]
            for arm, entry in ARMS.items()} for scope, spec in SCOPES.items()}
        save(output / "plan.json", dict(commands=commands, engine=plan["engine"], external_assets=inventory["external_assets"],
            scopes=SCOPES, timing=plan["timing"], no_automatic_retry=True, shared_thread_prelude=PRELUDE))
        if not args.execute:
            report.update(plan_validated=True, exit_code=0)
            return 0
        if sys.platform != "linux":
            raise RuntimeError("Real execution requires original Linux GPU environment")
        signal.signal(signal.SIGTERM, lambda signum, frame: (_ for _ in ()).throw(KeyboardInterrupt("Batch terminated")))
        materialize_assets(bundle, inventory)
        verify_assets(bundle)
        env = clean_environment()
        env.update(CUDA_VISIBLE_DEVICES="0", STREAM3D_WORKERS="16")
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
        engine = Path(plan["engine"]["server_path"]); exact(engine, ENGINE_SHA)
        for scope, spec in SCOPES.items():
            for arm in ARMS:
                folder = output / scope / arm
                target = folder / "trt_cache" / ENGINE_REL
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(engine, target); exact(target, ENGINE_SHA)
                report["model_runs_started"] += 1
                save(output / "batch_receipt.json", report)
                result = command(commands[scope][arm], folder / "console.log", plan["per_arm_seconds"], env,
                    monitor_fallback=True, resource_path=folder / "resource_samples.jsonl", cwd=runtime)
                report["arms"].append(dict(scope=scope, arm=arm, decoder=spec["decoder"], **result))
                if result["exit_code"] or result["stop_reason"]:
                    raise RuntimeError(scope + "/" + arm + " failed; preserve outputs and stop")
                status = read(folder / "run_status.json")
                validate_arm(status, indices[scope], spec)
                result.update(timing=status["timing"], performance=status["performance"],
                    predictions_sha256=sha(folder / "predictions.jsonl"), run_status_sha256=sha(folder / "run_status.json"),
                    decision_validation=validate_decisions(folder, indices[scope], plan, arm))
                receipt = dict(scope=scope, arm=arm, decoder=spec["decoder"], completed=True, **result)
                save(folder / "arm_receipt.json", receipt)
                report["arms"][-1] = receipt
                save(output / "batch_receipt.json", report)
            comparison = compare_scope(output / scope, indices[scope])
            save(output / scope / "equivalence_comparison.json", comparison)
            report.setdefault("comparisons", {})[scope] = comparison
            save(output / "batch_receipt.json", report)
        verify_assets(bundle)
        report.update(completed=True, exit_code=0,
            exact_semantic_equivalence=all(r["exact_semantic_equivalence"] for r in report["comparisons"].values()))
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), batch_wall_seconds=time.perf_counter() - begin)
        save(output / "batch_receipt.json", report); save(output / "run_status.json", report)
        (output / "exit_code.txt").write_text(str(report["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    raise SystemExit(main())
