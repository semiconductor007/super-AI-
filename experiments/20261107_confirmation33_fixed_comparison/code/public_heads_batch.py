"""Frozen public15 parent/joint/TCN full inference; plan-only unless --execute.

Unchanged run.py is a direct subprocess. No external runtime patches,
training, scoring, threshold search, decoder switch or second inference attempt.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback

RUNTIME_SHA = "74d465cc083efbecc7ac9715468b00592db7c42533bba9cb301ad8b997e19962"
MANIFEST_SHA = "2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4"
INDEX_SHA = "c92019b0e875ee300c4b8171833f02b050393a7a1dd612981ffc3e969faad97b"
BALL_SHA = "a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543"
ENGINE_REL = "8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine"
ENGINE_SHA = "ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a"
IDS = ["v000001", "v000010", "v000019", "v000028", "v000037", "v000038",
       "v000047", "v000057", "v000066", "v000075", "v000085", "v000094",
       "v000095", "v000106", "v000117"]
ARMS = {"P1": "participant.p1_pts_parallel:Solution", "JOINT": "participant.heads_joint:Solution", "TCN": "participant.heads_tcn:Solution"}
STOP_TEXT = ("缓存不可用", "从 ONNX 构建", "building TensorRT engine",
             "tensorrt_built", "回退 CPU 重试", "cpu_fallback")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def contained(root, relative):
    p = PurePosixPath(relative)
    if p.is_absolute() or ".." in p.parts or "\\" in str(relative) or ":" in str(relative):
        raise ValueError("Unsafe relative asset path")
    root = Path(root).resolve()
    target = root.joinpath(*p.parts)
    if target.is_symlink() or not target.resolve().is_relative_to(root):
        raise ValueError("Asset escapes its independent root")
    return target.resolve()


def exact(path, expected):
    if not Path(path).is_file() or sha(path) != expected:
        raise ValueError(f"Missing or changed frozen asset: {path}")


def verify_assets(bundle):
    """CPU hash/metadata validation only; no GT parsing or decoder/model import."""
    protocol = json.loads((bundle / "data/heads_runtime_protocol_v001.json").read_text(encoding="utf-8"))
    if (protocol["schema"] != "heads_runtime_protocol.v1" or
            protocol["arms"] != ARMS or protocol["arm_order"] != ["P1", "JOINT", "TCN"] or
            protocol["video_ids"] != IDS or protocol["video_count"] != 15 or
            protocol["frame_count"] != 2109 or protocol["decoder"] != "gpu" or
            protocol["model_runs_per_arm"] != 1 or protocol["engine_sha256"] != ENGINE_SHA):
        raise ValueError("Protocol invariants differ")
    for relative, expected in protocol["helper_source_sha256"].items():
        exact(contained(bundle, relative), expected)
    if set(protocol["helper_source_sha256"]) != {"code/public_heads_batch.py", "code/public_decode_preflight.py"}:
        raise ValueError("Protocol helper source coverage differs")
    exact(bundle / "rules/AGENTS.md", protocol["rules_sha256"])
    exact(bundle / "version/parent_runtime_manifest.json", RUNTIME_SHA)
    exact(bundle / "version/runtime_manifest.json", protocol["runtime_manifest_sha256"])
    runtime_manifest = json.loads((bundle / "version/runtime_manifest.json").read_text(encoding="utf-8"))
    rows = runtime_manifest["files"]
    names = [r["path"] for r in rows]
    runtime = bundle / "version/participant"
    if len(names) != protocol["runtime_file_count"] or len(set(names)) != len(names):
        raise ValueError("Runtime inventory count/duplicates differ")
    parent = json.loads((bundle / "version/parent_runtime_manifest.json").read_text(encoding="utf-8"))
    by_name = {row["path"]: row for row in rows}
    if len(parent["files"]) != 57 or any(by_name.get(row["path"], {}).get("sha256") != row["sha256"] for row in parent["files"]):
        raise ValueError("Original 57 parent assets changed")
    actual = {p.relative_to(runtime).as_posix() for p in runtime.rglob("*") if p.is_file()}
    if actual != set(names):
        raise ValueError("Runtime contains missing or extra files")
    for row in rows:
        p = contained(runtime, row["path"])
        exact(p, row["sha256"])
        if p.stat().st_size != row["bytes"]:
            raise ValueError("Runtime size mismatch")
    exact(runtime / "pingpang/participant/weights/ball.onnx", BALL_SHA)
    exact(runtime / "pingpang/participant/weights/heads_final_v001/manifest.json", protocol["head_weights_manifest_sha256"])
    exact(bundle / "input/manifest.json", MANIFEST_SHA)
    exact(bundle / "data/native_index.json", INDEX_SHA)
    index = json.loads((bundle / "data/native_index.json").read_text(encoding="utf-8"))
    manifest = json.loads((bundle / "input/manifest.json").read_text(encoding="utf-8"))
    clips, videos = index["clips"], manifest["videos"]
    if ([c["video_id"] for c in clips] != IDS or [v["video_id"] for v in videos] != IDS or
            index["dataset"] != "official_pingpang_public15" or
            index["not_native15_development_subset"] is not True or
            index["video_count"] != 15 or index["frame_count"] != 2109 or
            sum(c["frame_count"] for c in clips) != 2109):
        raise ValueError("Only official public15/2109 is authorized; native15 is different")
    wanted = {"manifest.json"}
    for clip, video in zip(clips, videos):
        for left, right in (("video_id", "video_id"), ("path", "path"), ("width", "width"),
                            ("height", "height"), ("frame_count", "n_frames")):
            if clip[left] != video[right]:
                raise ValueError("Manifest/native index mismatch")
        pts = clip["pts_seconds"]
        if len(pts) != clip["frame_count"] or any(not math.isfinite(x) for x in pts) or any(b <= a for a, b in zip(pts, pts[1:])):
            raise ValueError("Native index PTS invalid")
        media = contained(bundle / "input", clip["path"])
        exact(media, clip["media_sha256"])
        if media.stat().st_size != clip["media_bytes"]:
            raise ValueError("Media size mismatch")
        wanted.add(clip["path"])
    actual_input = {p.relative_to(bundle / "input").as_posix()
                    for p in (bundle / "input").rglob("*") if p.is_file()}
    if actual_input != wanted or len(wanted) != 16:
        raise ValueError("Input must contain only manifest and 15 videos, no GT")
    return protocol, index


def clean_environment():
    env = os.environ.copy()
    for key in list(env):
        if key in {"SOLUTION", "DECODER", "PYTHONPATH", "CUDA_VISIBLE_DEVICES"} or key.startswith("PINGPANG_"):
            env.pop(key)
    env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1",
               PYTHONUNBUFFERED="1", PINGPANG_BACKEND="tensorrt")
    return env


def process_tree_rss(pid):
    total, todo, visited = 0, [pid], set()
    while todo:
        current = todo.pop()
        if current in visited:
            continue
        visited.add(current)
        try:
            status = Path(f"/proc/{current}/status").read_text()
            for line in status.splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) / 1024
            todo.extend(map(int, Path(f"/proc/{current}/task/{current}/children").read_text().split()))
        except (OSError, ValueError):
            pass
    return total


def gpu_sample():
    result = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,utilization.gpu",
        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
    if result.returncode:
        return {"error": result.stderr.strip()}
    values = [line.split(",") for line in result.stdout.strip().splitlines()]
    if len(values) != 1:
        return {"error": "Expected one result for physical GPU device 0"}
    try:
        return {"device_memory_used_mb": float(values[0][0]), "device_gpu_utilization_percent": float(values[0][1])}
    except ValueError:
        return {"error": "Unparseable nvidia-smi resource values"}


def stop_group(proc):
    if proc.poll() is not None:
        return
    os.killpg(proc.pid, signal.SIGTERM)
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()


def command(cmd, log, timeout, env, monitor_fallback=False, resource_path=None, cwd=None):
    """Direct subprocess; observers remain outside its code and timing fields."""
    log.parent.mkdir(parents=True, exist_ok=True)
    save(log.with_suffix(".command.json"), {"command": cmd, "cwd": str(cwd) if cwd else None})
    start = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env, cwd=cwd, start_new_session=True)
    log.with_suffix(".pid").write_text(str(proc.pid), encoding="ascii")
    trigger, samples, sampling_stop = [], [], threading.Event()
    def read_lines():
        with log.open("w", encoding="utf-8") as f:
            for line in proc.stdout:
                f.write(line)
                f.flush()
                if monitor_fallback and any(token in line for token in STOP_TEXT):
                    trigger.append(line.strip())
    def observe():
        with resource_path.open("w", encoding="utf-8") as f:
            while not sampling_stop.is_set():
                row = {"elapsed_seconds": time.perf_counter() - start,
                       "process_tree_rss_mb": process_tree_rss(proc.pid)}
                try:
                    row.update(gpu_sample())
                except Exception as error:
                    row["error"] = str(error)
                samples.append(row)
                f.write(json.dumps(row, allow_nan=False) + "\n")
                f.flush()
                sampling_stop.wait(1)
    reader = threading.Thread(target=read_lines, daemon=True)
    reader.start()
    observer = threading.Thread(target=observe, daemon=True) if resource_path else None
    if observer:
        observer.start()
    reason = None
    try:
        while proc.poll() is None:
            if trigger:
                reason = "forbidden fallback/rebuild log: " + trigger[0]
                stop_group(proc)
                break
            if time.perf_counter() - start > timeout:
                reason = "external process timeout"
                stop_group(proc)
                break
            time.sleep(0.05)
        rc = proc.wait()
        # Captured immediately after process exit, before waiting on observer I/O.
        process_wall = time.perf_counter() - start
    except BaseException as error:
        stop_group(proc)
        rc = proc.wait()
        process_wall = time.perf_counter() - start
        reason = f"controller interrupted: {type(error).__name__}: {error}"
    finally:
        sampling_stop.set()
        reader.join(timeout=5)
        if observer:
            observer.join(timeout=7)
        proc.stdout.close()
    if trigger and reason is None:
        reason = "forbidden fallback/rebuild log: " + trigger[0]
    def peak(key):
        values = [r[key] for r in samples if key in r and math.isfinite(r[key])]
        return max(values) if values else None
    result = {"exit_code": rc, "pid": proc.pid, "process_wall_seconds": process_wall,
        "stop_reason": reason, "resource_observed_peaks": {
            "sample_interval_seconds": 1, "samples": len(samples), "physical_gpu_device": 0,
            "process_tree_rss_mb_peak": peak("process_tree_rss_mb"),
            "device_memory_used_mb_peak": peak("device_memory_used_mb"),
            "device_gpu_utilization_percent_peak": peak("device_gpu_utilization_percent"),
            "scope": "Observed samples on physical GPU 0; device-wide GPU, not exact process allocation peak"}}
    save(log.with_suffix(".process.json"), result)
    log.with_suffix(".exit_code.txt").write_text(str(rc) + "\n", encoding="ascii")
    return result


def validate_arm(status, index):
    rows = status["videos"]
    if status["status"] != "ok" or [r["video_id"] for r in rows] != IDS:
        raise ValueError("Arm did not complete all 15 videos in manifest order")
    for rec, clip in zip(rows, index["clips"]):
        if rec["status"] != "ok" or rec["frames"] != clip["frame_count"] or rec.get("cpu_fallback", False):
            raise ValueError("Arm frame count/failure/CPU fallback rejected")
    totals = status["totals"]
    if any(totals[key] != expected for key, expected in
           {"videos": 15, "ok": 15, "failed": 0, "skipped": 0, "cpu_fallback": 0, "frames": 2109}.items()):
        raise ValueError("Arm totals incomplete")
    if (status["solution_info"]["backend"] != "tensorrt_cached" or
            status["timing"]["engine_build_sec"] != 0 or
            status["validation"]["n_errors"] != 0 or
            status["performance"]["total_frames"] != 2109):
        raise ValueError("Arm cached backend/build/schema gate failed")


def validate_heads(folder, parent_folder, index, arm, protocol):
    """No model calls/labels: full-video helper equivalence and deletion ledger."""
    import importlib.util
    package = Path(__file__).resolve().parents[1] / "version/participant/pingpang/participant"
    module_path = package / "candidate_heads_2d_v001/features.py"
    spec = importlib.util.spec_from_file_location("sealed_public_head_features", module_path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    def lines(path):
        return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
    parents = lines(parent_folder / "predictions.jsonl")
    predicted = lines(folder / "predictions.jsonl")
    wanted, all_decisions, waits = [], [], []
    actual_files = {p.name for p in (folder/"heads_runtime").glob("*")}
    if actual_files != {vid + ".json" for vid in IDS}:
        raise ValueError("Heads runtime per-video receipt inventory differs")
    mode = "joint" if arm == "JOINT" else "tcn"
    for clip in index["clips"]:
        vid = clip["video_id"]
        doc = json.loads((folder/"heads_runtime"/(vid+".json")).read_text(encoding="utf-8"))
        if (doc["video_id"] != vid or doc["mode"] != mode or doc["frames"] != clip["frame_count"] or
                doc["detector_calls"] != clip["frame_count"] or doc["padding_calls"] != 1 or
                doc["pending"] != 0 or doc["closed"] is not True or
                len(doc["native_pts"]) != clip["frame_count"] or
                any(abs(a-b)>1e-9 for a,b in zip(doc["native_pts"],clip["pts_seconds"]))):
            raise ValueError("Heads lifecycle/clock differs")
        clock = doc["native_clock"]
        if (clock["native_pts_count"] != clip["frame_count"] or clock["fps_estimation_used"] is not False or
                clock.get("pts_parallel_used") is not True or clock.get("pts_parallel_fallback") is not None):
            raise ValueError("Heads AUTO2 native clock failed/fell back")
        by_id = {}
        for obs in doc["observations"]:
            fid = obs["frame_id"]
            if (type(fid) is not int or fid in by_id or not 0 <= fid < clip["frame_count"]-1 or
                    obs["pts"] != doc["native_pts"][fid] or
                    any(not math.isfinite(obs[k]) for k in ("x","y","conf")) or
                    not 0 <= obs["x"] < clip["width"] or not 0 <= obs["y"] < clip["height"] or not 0 <= obs["conf"] <= 1):
                raise ValueError("Raw observation native identity/value differs")
            by_id[fid] = obs
        if len(by_id) != doc["raw_observations"]:
            raise ValueError("Raw observation count differs")
        parent_events = [p for p in parents if p["video_id"] == vid]
        decisions = doc["decisions"]
        if (len(decisions) != len(parent_events) or len(decisions) != doc["parent_events"] or
                doc["deleted"] + doc["kept"] != len(decisions)):
            raise ValueError("Parent decision accounting differs")
        for parent, decision in zip(parent_events, decisions):
            fid = parent["frame_id"]
            if any(decision[k] != parent[v] for k,v in (("native_frame","frame_id"),("x","x"),("y","y"))):
                raise ValueError("Head arm added/reordered/moved original parent events")
            obs = by_id[fid]
            if decision["x"] != obs["x"] or decision["y"] != obs["y"]:
                raise ValueError("Exact parent center/raw XY differs")
            feature = helper.extract_candidate(doc["observations"], fid, doc["native_pts"], clip["width"], clip["height"])
            canonical = {key:feature[key] for key in ("sequence_2d","summary_2d")}
            digest = hashlib.sha256(json.dumps(canonical,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
            if feature["status_2d"] != "available" or digest != decision["feature_sha256"]:
                raise ValueError("Streaming feature differs from complete actual-video observations")
            if decision["slot_native_frames"] != [s["native_frame"] for s in feature["slots"]]:
                raise ValueError("Feature slot native identity differs")
            scores = decision["scores"]
            def valid_probs(values, count):
                return len(values)==count and all(math.isfinite(x) and 0<=x<=1 for x in values) and abs(sum(values)-1)<=2e-6
            t = scores["tcn_scores"]
            if not valid_probs(t,2) or type(scores["tcn_delete"]) is not bool or scores["tcn_delete"] != (t[1]>t[0]):
                raise ValueError("TCN probability/decision contract differs")
            delete = scores["tcn_delete"]
            if mode == "joint":
                m = scores["mlp_scores"]
                if (not valid_probs(m,3) or type(scores["mlp_delete"]) is not bool or
                        scores["mlp_delete"] != (m[1]>m[0] and m[1]>m[2]) or
                        type(scores["joint_delete"]) is not bool or scores["joint_delete"] != (delete and scores["mlp_delete"])):
                    raise ValueError("MLP/joint probability/decision contract differs")
                delete = scores["joint_delete"]
            if type(decision["deleted"]) is not bool or decision["deleted"] != delete:
                raise ValueError("Emitted deletion differs from frozen rule")
            release = decision["released_at_input_frame"]
            queued = decision["parent_emitted_at_input_frame"]
            if not (fid+1 <= queued <= release < clip["frame_count"]):
                raise ValueError("Invalid parent/release input-frame identity")
            if not decision["released_at_eof"] and doc["native_pts"][release-1] <= doc["native_pts"][fid]+.30+1e-12:
                raise ValueError("Future context was released before raw observation watermark")
            if decision["released_at_eof"] and release != clip["frame_count"]-1:
                raise ValueError("EOF release before complete frame sequence")
            if not delete:
                wanted.append(parent)
            waits.append(decision["added_wait_seconds"])
            all_decisions.append(decision)
        if sum(d["deleted"] for d in decisions) != doc["deleted"]:
            raise ValueError("Deleted total differs")
    if predicted != wanted:
        raise ValueError("Head predictions are not exactly frozen-rule deletions of parent outputs")
    status = json.loads((folder/"run_status.json").read_text(encoding="utf-8"))
    head_info = status["solution_info"]["heads_runtime"]
    if head_info["manifest_sha256"] != protocol["head_weights_manifest_sha256"] or head_info["device"] != "cpu" or head_info["mode"] != mode:
        raise ValueError("Executed heads weights/device/mode differs")
    return dict(verified=True,parent_events=len(all_decisions),kept=len(wanted),deleted=len(all_decisions)-len(wanted),
        complete_video_feature_hashes_equal=True, raw_frame_shift_applied_once=True,
        added_wait_seconds_max=max(waits,default=0.), added_wait_seconds_mean=sum(waits)/len(waits) if waits else 0.,
        receipt_sha256={vid:sha(folder/"heads_runtime"/(vid+".json")) for vid in IDS})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--engine-cache", type=Path, required=True)
    ap.add_argument("--timeout-sec", type=int, default=300)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError("Output reuse is prohibited; choose a new directory")
    if not 1 <= a.timeout_sec <= 300:
        raise ValueError("timeout-sec must be in [1,300]")
    a.output.mkdir(parents=True)
    a.output, bundle = a.output.resolve(), a.bundle_root.resolve()
    started = time.perf_counter()
    report = {"schema": "public15_batch_receipt.v1", "completed": False,
              "execute_requested": a.execute, "model_runs_started": 0,
              "started_at_utc": datetime.now(timezone.utc).isoformat(), "arms": [],
              "GT_read": False, "training_runs": 0, "scoring_runs": 0}
    try:
        protocol, index = verify_assets(bundle)
        runtime = bundle / "version/participant"
        env = clean_environment()
        commands = {arm: [sys.executable, "-B", str(runtime / "pingpang/run.py"),
            "--input", str(bundle / "input"), "--output", str(a.output / arm),
            "--solution", entry, "--decoder", "gpu", "--timeout-sec", str(a.timeout_sec)]
            for arm, entry in ARMS.items()}
        report.update(protocol_sha256=sha(bundle / "data/heads_runtime_protocol_v001.json"),
            runtime_manifest_sha256=protocol["runtime_manifest_sha256"], native_index_sha256=INDEX_SHA,
            input_manifest_sha256=MANIFEST_SHA, rules_sha256=protocol["rules_sha256"])
        save(a.output / "plan.json", {"commands": commands, "arm_order": list(ARMS),
            "engine_source": str(a.engine_cache / ENGINE_REL), "engine_sha256": ENGINE_SHA,
            "runtime_files_verified": protocol["runtime_file_count"], "parent_files_verified": 57, "input_media_verified": 15, "frames": 2109,
            "execute_requested": a.execute, "decoder": "gpu", "no_automatic_rerun": True,
            "no_build_intended": True, "cold_build_guaranteed_disabled": False,
            "fallback_monitor_limit": "Unchanged framework may begin work before asynchronous log-triggered termination",
            "timing": protocol["timing"]})
        if not a.execute:
            report["plan_validated"] = True
            return 0
        if sys.platform != "linux":
            raise RuntimeError("Execution is restricted to the Linux server")
        def terminate_requested(signum, frame):
            # A launcher timeout must unwind command(), which kills its child
            # process group including the independently spawned ffmpeg process.
            raise KeyboardInterrupt(f"Termination signal {signum}")
        signal.signal(signal.SIGTERM, terminate_requested)
        checks = [(["nvidia-smi", "-L"], "gpu_inventory"),
                  (["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], "gpu_busy")]
        for task in ("pingpang", "basketball"):
            checks.extend([([sys.executable, "-B", str(runtime / task / "integrity.py"), "--verify"], task + "_integrity"),
                           ([sys.executable, "-B", str(runtime / task / "scripts/check_env.py")], task + "_environment")])
        checks.extend([(["ffmpeg", "-version"], "ffmpeg_version"),
                       ([sys.executable, "-B", "-c", "import av,numpy,torch,tensorrt; print('av',av.__version__,'numpy',numpy.__version__,'torch',torch.__version__,'tensorrt',tensorrt.__version__)"], "versions")])
        for cmd, name in checks:
            result = command(cmd, a.output / "checks" / f"{name}.log", 120, env, cwd=bundle)
            if result["exit_code"] != 0 or result["stop_reason"]:
                raise RuntimeError(f"Environment check failed: {name}")
            if name == "gpu_busy" and (a.output / "checks/gpu_busy.log").read_text(encoding="utf-8").strip():
                raise RuntimeError("An existing GPU compute process is active; stop without running batch")
        exact(a.engine_cache / ENGINE_REL, ENGINE_SHA)
        preflight_script = bundle / "code/public_decode_preflight.py"
        for mode in ("decode", "engine"):
            cmd = [sys.executable, "-B", str(preflight_script), "--bundle-root", str(bundle),
                   "--output", str(a.output / (mode + "_preflight")), "--mode", mode, "--execute"]
            if mode == "engine":
                cmd.extend(["--engine-cache", str(a.engine_cache.resolve())])
            result = command(cmd, a.output / "checks" / f"{mode}_preflight.log",
                             600 if mode == "decode" else 120, env, cwd=bundle)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError(f"{mode} gate failed; no model inference started")
            report[mode + "_preflight_process_wall_seconds"] = result["process_wall_seconds"]
        for arm, entry in ARMS.items():
            # Fresh process, no reused predictions; all input/runtime SHA checked again.
            verify_assets(bundle)
            folder = a.output / arm
            target = folder / "trt_cache" / ENGINE_REL
            target.parent.mkdir(parents=True, exist_ok=True)
            exact(a.engine_cache / ENGINE_REL, ENGINE_SHA)
            shutil.copyfile(a.engine_cache / ENGINE_REL, target)
            exact(target, ENGINE_SHA)
            receipt = {"schema": "public15_arm_receipt.v1", "completed": False,
                "arm": arm, "entrypoint": entry, "decoder": "gpu",
                "input_manifest_sha256": MANIFEST_SHA, "native_index_sha256": INDEX_SHA,
                "runtime_manifest_sha256": protocol["runtime_manifest_sha256"], "protocol_sha256": report["protocol_sha256"],
                "engine_sha256": ENGINE_SHA, "no_build_intended": True,
                "cold_build_guaranteed_disabled": False, "fallbacks_accepted": False,
                "runtime_AUTO2_telemetry": "Parent unchanged; heads arms export own native clock and deletion receipts, included in their timing",
                "predictions_sha256": None, "run_status_sha256": None, "exit_code": None}
            save(folder / "arm_receipt.json", receipt)
            report["model_runs_started"] += 1
            save(a.output / "batch_receipt.json", report)
            try:
                result = command(commands[arm], folder / "console.log", a.timeout_sec, env,
                    monitor_fallback=True, resource_path=folder / "resource_samples.jsonl", cwd=bundle)
                receipt.update(result)
                if result["exit_code"] or result["stop_reason"]:
                    raise RuntimeError(f"{arm} process failed or forbidden fallback detected")
                status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
                validate_arm(status, index)
                if arm != "P1":
                    receipt["heads_runtime_validation"] = validate_heads(folder, a.output / "P1", index, arm, protocol)
                exact(target, ENGINE_SHA)
                verify_assets(bundle)
                receipt["completed"] = True
            except BaseException as error:
                receipt["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                for name in ("predictions", "run_status"):
                    p = folder / (name + (".jsonl" if name == "predictions" else ".json"))
                    if p.is_file():
                        receipt[name + "_sha256"] = sha(p)
                save(folder / "arm_receipt.json", receipt)
                report["arms"].append({"arm": arm, "completed": receipt["completed"],
                    "receipt_sha256": sha(folder / "arm_receipt.json")})
                save(a.output / "batch_receipt.json", report)
        report["completed"] = True
        return 0
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        report["traceback"] = traceback.format_exc()
        return 1
    finally:
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["batch_wall_seconds"] = time.perf_counter() - started
        save(a.output / "batch_receipt.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
