"""One bounded native10 evidence smoke, plan-only unless --execute.

No event output, GT, scoring, training or automatic expansion. Model exceptions
fail the batch; ordinary unavailable evidence preserves the candidate/video.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import traceback

from build_evidence_plan import SMOKE_IDS, load, save, sha, require
from package_evidence import verify_bundle


def inputs(base, plan):
    videos = {v["clip_id"]: v for v in load(base / "data/videos.json")["clips"]}
    require(len(videos) == 121 and sum(v["frame_count"] for v in videos.values()) == 19778, "121 input scope differs")
    observations = {vid: [] for vid in videos}
    by_input = {}
    for line in (base / "data/observations.jsonl").read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        vid, fid = o["video_id"], o["input_frame"]
        require(vid in videos and fid == len(observations[vid]), "Observation outside121/order/duplicate")
        m = videos[vid]
        require((o["width"], o["height"]) == (m["width"], m["height"]) and o["input_pts_seconds"] == m["pts_seconds"][fid], "Observation dimensions/PTS mismatch")
        expected_native = fid - 1 if fid > 0 else None  # Verification, not another remapping.
        require(o["native_frame"] == expected_native and o["center_is_padding"] == (fid == 0), "Frozen ch1 mapping differs")
        require(o["native_pts_seconds"] == (None if fid == 0 else m["pts_seconds"][fid - 1]), "Frozen source PTS differs")
        observations[vid].append(o)
        by_input[vid, fid] = o
    require(len(by_input) == 19778 and all(len(observations[v]) == videos[v]["frame_count"] for v in videos), "Incomplete observation stream")
    raw_seen, warmups = set(), 0
    with (base / "data/probe_raw_ball.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            r = json.loads(line)
            if r["video_id"] is None:
                warmups += 1
                require(r == {"detection": None, "height": 288, "input_frame_id": 0, "video_id": None, "width": 512}, "Warmup identity mismatch")
                continue
            key = r["video_id"], r["input_frame_id"]
            require(key in by_input and key not in raw_seen, "Raw ID/duplicate mismatch")
            raw_seen.add(key)
            o = by_input[key]
            require(r["detection"] == o["detection"] and (r["width"], r["height"]) == (o["width"], o["height"]), "Raw cache association differs")
    require(warmups == 1 and raw_seen == set(by_input), "Raw cache coverage incomplete")
    candidates = {vid: [] for vid in videos}
    ids = set()
    with (base / "data/candidates.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            c = json.loads(line)
            vid, fid = c["video_id"], c["native_frame"]
            require(vid in videos and c["candidate_id"] == f"{vid}:{fid}" and c["candidate_id"] not in ids, "Candidate ID mismatch")
            ids.add(c["candidate_id"])
            o = by_input[vid, c["center_observation"]["input_frame"]]
            require(o["native_frame"] == fid and o["native_pts_seconds"] == c["native_pts_seconds"] and
                    o["detection"] == {k: c["center_observation"][k] for k in ("x", "y", "conf")}, "Candidate/raw/native center mismatch")
            candidates[vid].append(c)
    require(len(ids) == 921 and sum(len(candidates[v]) for v in SMOKE_IDS) == 143, "Candidate scope differs")
    for row in plan["videos"]:
        vid = row["video_id"]
        require(row["frame_count"] == videos[vid]["frame_count"] and row["media_sha256"] == videos[vid]["media_sha256"], "Plan/native metadata mismatch")
        if row["selected_for_first_smoke"]:
            media = base / row["bundle_media_path"]
            require(sha(media) == row["media_sha256"] and media.stat().st_size == row["media_bytes"], "Smoke original media mismatch")
    return videos, observations, candidates


def decoded_frames(path, meta, target):
    """Same CPU PyAV/RGB24 policy as official core; preserve native PTS/order."""
    import av
    rows, started = 0, time.perf_counter()
    with target.open("x", encoding="utf-8") as log:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            for frame in container.decode(stream):
                require(rows < meta["frame_count"], "Decoded excess frames")
                require(frame.pts is not None and frame.time_base is not None and not frame.is_corrupt, "Missing/corrupt native frame")
                pts = float(frame.pts * frame.time_base)
                require(math.isfinite(pts) and abs(pts - meta["pts_seconds"][rows]) <= 1e-9, "Native decoded PTS/order mismatch")
                require((frame.width, frame.height) == (meta["width"], meta["height"]), "Native dimensions differ")
                rgb = frame.to_ndarray(format="rgb24")
                digest = hashlib.sha256(rgb.tobytes()).hexdigest()
                log.write(json.dumps({"frame_id": rows, "pts_ticks": frame.pts, "time_base": str(frame.time_base),
                                      "pts_seconds": pts, "rgb_sha256": digest}) + "\n")
                log.flush()
                yield {"frame_id": rows, "pts_seconds": pts, "rgb": rgb}
                rows += 1
        require(rows == meta["frame_count"], "Native decoded frame count differs")
    save(target.with_suffix(".receipt.json"), {"completed": True, "frames": rows, "rgb_hash_file_sha256": sha(target),
        "decode_and_hash_generator_seconds": time.perf_counter() - started,
        "scope": "Generator lifetime includes consumer work between yields; not isolated decoder FPS",
        "old_rgb_hash_comparison_available": False})


def check_command(command, output, name):
    started = time.perf_counter()
    # Same process group as this runner: outer timeout kills preflight descendants.
    with (output / f"{name}.log").open("wb") as stream:
        proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT)
        save(output / f"{name}.command.json", {"argv": command, "pid": proc.pid})
        try:
            code = proc.wait(timeout=90)
        except BaseException:
            proc.kill()
            proc.wait()
            raise
    save(output / f"{name}.receipt.json", {"exit_code": code, "wall_seconds": time.perf_counter() - started})
    require(code == 0, "Environment/integrity preflight failed: " + name)
    return (output / f"{name}.log").read_text(encoding="utf-8", errors="replace")


def observe_resources(output, stop, rows):
    with output.open("w", encoding="utf-8") as stream:
        while not stop.is_set():
            row = {"monotonic_seconds": time.perf_counter(), "physical_gpu_device": 0}
            try:
                for line in Path("/proc/self/status").read_text().splitlines():
                    if line.startswith(("VmRSS:", "VmHWM:")):
                        row[line.split(":")[0] + "_mb"] = int(line.split()[1]) / 1024
                p = subprocess.run(["nvidia-smi", "--id=0", "--query-gpu=memory.used,utilization.gpu",
                                    "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
                require(p.returncode == 0, "nvidia-smi resource query failed")
                mem, util = p.stdout.strip().split(",")
                row.update(device_memory_used_mb=float(mem), device_gpu_utilization_percent=float(util))
            except Exception as error:
                row["error"] = str(error)
            rows.append(row)
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            stop.wait(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    require(not a.output.exists(), "Output reuse prohibited")
    a.output.mkdir(parents=True)
    base, out = a.bundle_root.resolve(), a.output.resolve()
    started = time.perf_counter()
    status = {"schema": "native_dual_evidence_batch.v1", "completed": False, "execute_requested": a.execute,
              "exit_code": 1, "pid": os.getpid(), "argv": sys.argv, "started_utc": datetime.now(timezone.utc).isoformat(),
              "videos": [], "training_runs": 0, "scoring_runs": 0, "event_outputs": False,
              "automatic_expansion": False, "automatic_retries": 0, "model_load_attempts": 0}
    (out / "batch.pid").write_text(str(os.getpid()) + "\n", encoding="ascii")
    models, resource_thread, resource_rows = None, None, []
    stop_resources = threading.Event()
    stream = (out / "run.log").open("w", encoding="utf-8")
    def log(text):
        print(text, flush=True)
        stream.write(text + "\n")
        stream.flush()
    def termination(signum, frame):
        raise KeyboardInterrupt(f"Termination signal {signum}")
    try:
        _, plan = verify_bundle(base)
        videos, observations, candidates = inputs(base, plan)
        status.update(plan_sha256=sha(base / "data/evidence_plan_v001.json"),
                      protocol_sha256=sha(base / "data/evidence_protocol_v001.json"),
                      payload_manifest_sha256=sha(base / "PAYLOAD_MANIFEST.json"),
                      raw_ball_sha256=sha(base / "data/probe_raw_ball.jsonl"), input_identity_verified=True)
        commands = [["nvidia-smi", "-L"], ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]]
        for task in ("pingpang", "basketball"):
            commands.extend([[sys.executable, "-B", f"/mnt/storage/participant/{task}/integrity.py", "--verify"],
                             [sys.executable, "-B", f"/mnt/storage/participant/{task}/scripts/check_env.py"]])
        save(out / "plan.json", {"execute": a.execute, "commands": commands, "smoke_video_ids": SMOKE_IDS,
            "smoke_bounds": plan["smoke_bounds"], "model_api": plan["runtime_model_api"],
            "fixed_resources": plan["fixed_resources"], "rules_snapshot_sha256": sha(base / "rules/AGENTS.md"),
            "global_AGENTS_restoration": False, "old_rgb_provenance_limit": plan["rgb_provenance_limit"]})
        if not a.execute:
            status.update(exit_code=0, plan_validated=True, models_loaded=0)
            log("Plan-only passed: all sealed files and raw/native candidate identities; 10 videos/3080 frames/143 windows. No model imported.")
            return 0
        require(sys.platform == "linux", "GPU execution is restricted to the fixed Linux environment")
        signal.signal(signal.SIGTERM, termination)
        signal.signal(signal.SIGALRM, termination)
        signal.alarm(1200)
        for key in list(os.environ):
            if key in ("PYTHONPATH", "SOLUTION", "DECODER") or key.startswith("PINGPANG_"):
                os.environ.pop(key, None)
        os.environ.update(CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
        checks = out / "checks"
        checks.mkdir()
        for i, cmd in enumerate(commands):
            text = check_command(cmd, checks, f"preflight_{i:02d}")
            if i == 1:
                require(not text.strip(), "Existing GPU workload detected; stop without model loading")
        import av
        import numpy as np
        import torch
        import cv2
        require(torch.__version__.split("+")[0] == "2.1.2" and np.__version__ == "1.26.4" and av.__version__ == "17.1.0", "Fixed torch/numpy/PyAV environment differs; do not upgrade")
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        save(out / "environment.json", {"python": sys.version, "torch": torch.__version__, "numpy": np.__version__,
             "pyav": av.__version__, "opencv": cv2.__version__, "cuda_build": torch.version.cuda,
             "physical_gpu": 0, "cv_threads": cv2.getNumThreads(), "torch_threads": torch.get_num_threads()})
        sys.path.insert(0, str(base / "version/participant/pingpang"))
        from participant.native_dual_evidence_v001.models import PublicModels
        from participant.native_dual_evidence_v001.evidence import extract_video
        resource_thread = threading.Thread(target=observe_resources, args=(out / "resource_samples.jsonl", stop_resources, resource_rows), daemon=True)
        resource_thread.start()
        weights = base / "version/participant/pingpang/participant/weights/public"
        status["model_load_attempts"] = 1
        save(out / "batch_status.json", status)
        models = PublicModels(table_weights=weights / "table_keypoints_b2.pt", lifting_weights=weights / "uplifting_ours.pt", device="cuda:0", batch_size=16)
        save(out / "models_loaded.json", models.receipt())
        selected = {v["video_id"]: v for v in plan["videos"] if v["selected_for_first_smoke"]}
        for vid in SMOKE_IDS:
            v, p = videos[vid], selected[vid]
            folder = out / "videos" / vid
            folder.mkdir(parents=True)
            current = {"video_id": vid, "status": "running", "candidates": len(candidates[vid]),
                       "model_receipt_before": models.receipt()}
            status["videos"].append(current)
            save(out / "batch_status.json", status)
            t = time.perf_counter()
            log(f"Starting {vid}: {v['frame_count']} native frames, {len(candidates[vid])} fixed candidate windows")
            frames = decoded_frames(base / p["bundle_media_path"], v, folder / "rgb_frames.jsonl")
            try:
                result = extract_video(meta={"video_id": vid, "width": v["width"], "height": v["height"],
                        "frame_count": v["frame_count"], "media_sha256": v["media_sha256"]}, native_pts=v["pts_seconds"],
                    observations=[{"frame_id": o["native_frame"], **o["detection"]} for o in observations[vid]
                                  if not o["center_is_padding"] and o["detection"] is not None],
                    candidates=[{"candidate_id": c["candidate_id"], "frame_id": c["native_frame"],
                                 **{k: c["center_observation"][k] for k in ("x", "y", "conf")}} for c in candidates[vid]],
                    frames=frames, models=models)
                require(len(result["windows"]) == len(candidates[vid]), "Runtime dropped or added candidate windows")
                require({w["candidate_id"] for w in result["windows"]} == {c["candidate_id"] for c in candidates[vid]}, "Runtime candidate identity mismatch")
                require(len(result["reference"]["attempts"]) <= 5, "Reference budget exceeded")
                require(all(w["status"] in ("not_attempted", "inferred", "unavailable") for w in result["windows"]), "Unknown state contract differs")
                require("events" not in result, "Event outputs are outside evidence-only scope")
                save(folder / "evidence.json", result)
                counts = Counter(w["status"] for w in result["windows"])
                reasons = Counter(w.get("reason", "unspecified") for w in result["windows"] if w["status"] != "inferred")
                current.update(status="completed", window_statuses=dict(counts), unknown_reasons=dict(reasons),
                    evidence_sha256=sha(folder / "evidence.json"), rgb_hashes_sha256=sha(folder / "rgb_frames.jsonl"))
                log(f"Completed {vid}: {dict(counts)}; ordinary unknowns retained")
            except BaseException as error:
                current.update(status="failed", error=f"{type(error).__name__}: {error}")
                raise
            finally:
                frames.close()
                current.update(wall_seconds=time.perf_counter() - t, model_receipt_after=models.receipt())
                save(folder / "receipt.json", current)
                save(out / "batch_status.json", status)
        counts = models.receipt()["counts"]
        require(counts["table_model_attempts"] <= 50 and counts["lifting_windows_attempted"] <= 143,
                "Fixed model invocation budget exceeded")
        verify_bundle(base)
        status.update(completed=True, exit_code=0)
        return 0
    except BaseException as error:
        status.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        log(status["traceback"])
        return 1
    finally:
        if models is not None:
            try:
                status["models_final"] = models.receipt()
                models.close()
                status["models_closed"] = True
            except Exception as error:
                status.update(completed=False, exit_code=1, close_error=str(error))
        if sys.platform == "linux" and a.execute:
            signal.alarm(0)
        stop_resources.set()
        if resource_thread:
            resource_thread.join(timeout=7)
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), runner_wall_seconds=time.perf_counter() - started,
                      resource_sample_count=len(resource_rows), resource_scope="Observed one-second plus query latency; physical GPU0 device-wide, not exact peaks")
        status["resource_observed_peaks"] = {key: max((r[key] for r in resource_rows if key in r), default=None)
            for key in ("VmRSS_mb", "VmHWM_mb", "device_memory_used_mb", "device_gpu_utilization_percent")}
        save(out / "batch_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")
        stream.close()
        # Cleanup failures must also change the actual process exit disposition.
        return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
