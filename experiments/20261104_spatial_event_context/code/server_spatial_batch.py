"""Collect label-free table/3D evidence for the fixed 121 development videos."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import math
import os
from pathlib import Path, PurePosixPath
import signal
import sys
import threading
import time
import traceback

from reference_bundle import load, save, sha, require
from reference_parent_io import decoded_frames, check_command, observe_resources


INPUT_HASHES = {
    "videos": "d6ded19c22b942e4206a2340e46c015fce663e193107400667c755bcff822a99",
    "observations": "f1fab01e1c066f5c92a999a69daacf387361854bf2e39de3b94986bfe19b04eb",
}
WEIGHT_HASHES = {
    "table": "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df",
    "lifting": "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77",
}
EXPECTED = {"videos": 121, "frames": 19778, "centers": 17028}


def read_inputs(base, plan):
    """Verify native identities without opening media or loading a model."""
    require(plan["schema"] == "spatial_evidence_plan.v1", "Plan schema differs")
    require(plan["expected"] == EXPECTED, "Fixed development scope differs")
    require(plan["reference_policy"] == "repair" and plan["timeout_seconds"] == 1800,
            "Fixed policy/budget differs")
    paths = {}
    for name in ("videos", "observations", "centers"):
        item = plan["inputs"][name]
        relative = PurePosixPath(item["path"])
        require(not relative.is_absolute() and ".." not in relative.parts,
                "Input path must remain within bundle")
        path = (base / item["path"]).resolve()
        require(path.is_relative_to(base), "Input path escapes bundle")
        require(sha(path) == item["sha256"], "Input hash differs: " + name)
        if name in INPUT_HASHES:
            require(item["sha256"] == INPUT_HASHES[name], "Source identity differs: " + name)
        paths[name] = path

    clips = load(paths["videos"])["clips"]
    videos = {v["clip_id"]: v for v in clips}
    require(len(clips) == len(videos) == EXPECTED["videos"] and
            sum(v["frame_count"] for v in clips) == EXPECTED["frames"],
            "Video coverage differs")
    observations = {vid: [] for vid in videos}
    eligible = {}
    import json
    with paths["observations"].open(encoding="utf-8") as stream:
        for line in stream:
            o = json.loads(line)
            vid, fid = o["video_id"], o["input_frame"]
            require(vid in videos and fid == len(observations[vid]),
                    "Observation video/order/duplicate differs")
            v = videos[vid]
            require(0 <= fid < v["frame_count"] and
                    (o["width"], o["height"]) == (v["width"], v["height"]) and
                    o["input_pts_seconds"] == v["pts_seconds"][fid],
                    "Observation frame/dimensions/PTS differs")
            # Check the already-applied ch1 mapping; do not remap a second time.
            require(o["native_frame"] == (fid - 1 if fid else None) and
                    o["center_is_padding"] == (fid == 0) and
                    o["native_pts_seconds"] == (v["pts_seconds"][fid - 1] if fid else None),
                    "Native observation identity differs")
            observations[vid].append(o)
            d = o["detection"]
            if fid and d is not None and d["conf"] >= 0.75:
                require(all(math.isfinite(d[k]) for k in ("x", "y", "conf")),
                        "Nonfinite candidate detection")
                eligible[f"{vid}:{o['native_frame']}"] = o
    require(sum(map(len, observations.values())) == EXPECTED["frames"] and
            all(len(observations[vid]) == v["frame_count"] for vid, v in videos.items()),
            "Observation stream incomplete")
    require(len(eligible) == EXPECTED["centers"], "Dense observation scope differs")

    centers = {vid: [] for vid in videos}
    seen = set()
    with paths["centers"].open(encoding="utf-8") as stream:
        for line in stream:
            c = json.loads(line)
            cid, vid = c["candidate_id"], c["video_id"]
            require(cid in eligible and cid not in seen and vid in videos,
                    "Center not a unique eligible observation")
            o = eligible[cid]
            require(cid == f"{vid}:{c['native_frame']}" and vid == o["video_id"] and
                    c["native_frame"] == o["native_frame"] and
                    c["native_pts_seconds"] == o["native_pts_seconds"] and
                    c["center_observation"]["input_frame"] == o["input_frame"] and
                    {k: c["center_observation"][k] for k in ("x", "y", "conf")} == o["detection"],
                    "Center native frame/PTS/XY differs")
            seen.add(cid)
            centers[vid].append(c)
    require(seen == set(eligible), "Dense centers incomplete")
    for items in centers.values():
        items.sort(key=lambda c: c["native_frame"])

    planned = {v["video_id"]: v for v in plan["videos"]}
    require(len(plan["videos"]) == len(planned) and set(planned) == set(videos),
            "Planned media membership differs")
    for vid, v in planned.items():
        require(v["media_sha256"] == videos[vid]["media_sha256"] and v["media_bytes"] > 0 and
                PurePosixPath(v["media_path"]).is_absolute(), "Planned media identity differs")
    require(set(plan["weights"]) == set(WEIGHT_HASHES), "Public model set differs")
    for name, item in plan["weights"].items():
        require(item["sha256"] == WEIGHT_HASHES[name] and
                PurePosixPath(item["path"]).is_absolute(), "Public model identity differs")
    return videos, observations, centers, planned


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    base, out = a.bundle_root.resolve(), a.output.resolve()
    require(not out.exists(), "Preserve prior run")
    out.mkdir(parents=True)
    started = time.perf_counter()
    models, thread = None, None
    samples, stop = [], threading.Event()
    status = dict(schema="spatial_evidence_batch.v1", completed=False, exit_code=1,
                  pid=os.getpid(), argv=sys.argv, started_utc=datetime.now(timezone.utc).isoformat(),
                  execute_requested=a.execute, videos=[], model_load_attempts=0,
                  training_runs=0, scoring_runs=0, event_outputs=False,
                  automatic_retries=0, automatic_expansion=False)
    (out / "batch.pid").write_text(str(os.getpid()) + "\n", encoding="ascii")

    def termination(signum, frame):
        raise KeyboardInterrupt("Fixed spatial batch terminated")

    try:
        plan = load(base / "data/spatial_plan.json")
        videos, observations, centers, planned = read_inputs(base, plan)
        status.update(plan_sha256=sha(base / "data/spatial_plan.json"),
                      input_identity_verified=True, input_hashes=plan["inputs"])
        commands = [["nvidia-smi", "-L"],
                    ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]]
        for task in ("pingpang", "basketball"):
            commands.extend([[sys.executable, "-B", f"/mnt/storage/participant/{task}/integrity.py", "--verify"],
                             [sys.executable, "-B", f"/mnt/storage/participant/{task}/scripts/check_env.py"]])
        save(out / "plan.json", dict(reference_policy="repair", video_ids=list(planned), **EXPECTED,
             model_loads=1, table_calls_max=605, lifting_windows_max=17028, commands=commands,
             execute=a.execute, timeout_seconds=1800, default_entry_changed=False,
             torch_threads=2, opencv_threads=1, lifting_batch_size=16))
        if not a.execute:
            status.update(exit_code=0, completed=True, plan_validated=True, models_loaded=0)
            print("Plan-only valid: repair, 121 videos, 17028 observation centers; no model/media opened.")
        else:
            require(sys.platform == "linux", "Real execution requires frozen Linux GPU environment")
            signal.signal(signal.SIGTERM, termination)
            signal.signal(signal.SIGALRM, termination)
            signal.alarm(1800)
            for key in list(os.environ):
                if key in ("PYTHONPATH", "SOLUTION", "DECODER") or key.startswith("PINGPANG_"):
                    os.environ.pop(key, None)
            os.environ.update(CUDA_VISIBLE_DEVICES="0", HF_HUB_OFFLINE="1",
                              TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1")
            for row in planned.values():
                path = Path(row["media_path"])
                require(path.stat().st_size == row["media_bytes"] and sha(path) == row["media_sha256"],
                        "Server media differs: " + row["video_id"])
            for name, row in plan["weights"].items():
                require(sha(Path(row["path"])) == row["sha256"], "Public model bytes differ: " + name)
            status["server_assets_verified"] = True
            checks = out / "checks"
            checks.mkdir()
            for i, command in enumerate(commands):
                output = check_command(command, checks, f"preflight_{i:02d}")
                if i == 1:
                    require(not output.strip(), "Existing GPU work; stop")
            import av
            import torch
            import numpy as np
            import cv2
            require(torch.__version__.split("+")[0] == "2.1.2" and np.__version__ == "1.26.4" and
                    av.__version__ == "17.1.0", "Fixed environment differs")
            cv2.setNumThreads(1)
            torch.set_num_threads(2)
            save(out / "environment.json", dict(python=sys.version, torch=torch.__version__,
                 numpy=np.__version__, pyav=av.__version__, opencv=cv2.__version__))
            sys.path.insert(0, str(base / "version/participant/pingpang"))
            from participant.reference_native_evidence_v001.models import PublicModels
            from participant.reference_native_evidence_v001.evidence import extract_video
            thread = threading.Thread(target=observe_resources,
                                      args=(out / "resource_samples.jsonl", stop, samples), daemon=True)
            thread.start()
            status["model_load_attempts"] = 1
            save(out / "batch_status.json", status)
            models = PublicModels(table_weights=Path(plan["weights"]["table"]["path"]),
                                  lifting_weights=Path(plan["weights"]["lifting"]["path"]),
                                  device="cuda:0", batch_size=16)
            before = models.receipt()
            save(out / "models_loaded.json", before)
            for vid, row in planned.items():
                v = videos[vid]
                folder = out / "videos" / vid
                folder.mkdir(parents=True)
                current = dict(video_id=vid, status="running", candidates=len(centers[vid]),
                               model_receipt_before=models.receipt())
                status["videos"].append(current)
                save(out / "batch_status.json", status)
                video_started = time.perf_counter()
                frames = decoded_frames(Path(row["media_path"]), v, folder / "rgb_frames.jsonl")
                try:
                    result = extract_video(
                        meta=dict(video_id=vid, width=v["width"], height=v["height"],
                                  frame_count=v["frame_count"], media_sha256=v["media_sha256"]),
                        native_pts=v["pts_seconds"],
                        observations=[dict(frame_id=o["native_frame"], **o["detection"])
                                      for o in observations[vid]
                                      if not o["center_is_padding"] and o["detection"] is not None],
                        candidates=[dict(candidate_id=c["candidate_id"], frame_id=c["native_frame"],
                                         pts_seconds=c["native_pts_seconds"],
                                         **{k: c["center_observation"][k] for k in ("x", "y", "conf")})
                                    for c in centers[vid]],
                        frames=frames, models=models, reference_policy="repair")
                    require(len(result["windows"]) == len(centers[vid]) and
                            {w["candidate_id"] for w in result["windows"]} ==
                            {c["candidate_id"] for c in centers[vid]}, "Center evidence coverage differs")
                    require(all(w["status"] in ("inferred", "unavailable") for w in result["windows"]),
                            "Incomplete candidate disposition")
                    require(len(result["reference"]["attempts"]) <= 5 and "events" not in result,
                            "Budget/scope violation")
                    save(folder / "evidence.json", result)
                    current.update(status="completed",
                        window_statuses=dict(Counter(w["status"] for w in result["windows"])),
                        unavailable_reasons=dict(Counter(w["reason"] for w in result["windows"]
                                                        if w["status"] == "unavailable")),
                        rgb_sequence_sha256=result["image_identity"]["rgb_sequence_sha256"],
                        evidence_sha256=sha(folder / "evidence.json"),
                        rgb_hashes_sha256=sha(folder / "rgb_frames.jsonl"))
                    print(vid, current["window_statuses"], flush=True)
                except BaseException as error:
                    current.update(status="failed", error=f"{type(error).__name__}: {error}")
                    raise
                finally:
                    frames.close()
                    current.update(wall_seconds=time.perf_counter() - video_started,
                                   model_receipt_after=models.receipt())
                    save(folder / "receipt.json", current)
                    save(out / "batch_status.json", status)
            after = models.receipt()
            delta = {k: after["counts"][k] - before["counts"][k] for k in after["counts"]}
            require(delta["table_model_attempts"] <= 605 and
                    delta["lifting_windows_attempted"] <= EXPECTED["centers"], "Model budget exceeded")
            require(len(status["videos"]) == EXPECTED["videos"] and
                    all(r["status"] == "completed" for r in status["videos"]), "Incomplete video coverage")
            status.update(completed=True, exit_code=0, model_count_delta=delta,
                          timing_scope="Evidence collection including native decode, no ball detector or event decision; not competition FPS")
    except BaseException as error:
        status.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        print(status["traceback"], flush=True)
    finally:
        if models is not None:
            try:
                status["models_final"] = models.receipt()
                models.close()
                status["models_closed"] = True
            except BaseException as error:
                status.update(completed=False, exit_code=1, close_error=str(error))
        if sys.platform == "linux" and a.execute:
            signal.alarm(0)
        stop.set()
        if thread:
            thread.join(timeout=7)
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                      runner_wall_seconds=time.perf_counter() - started, resource_samples=len(samples),
                      resource_scope="Observed samples; physical GPU0 device-wide, not exact process peaks")
        status["resource_observed_peaks"] = {
            k: max((r[k] for r in samples if k in r), default=None)
            for k in ("VmRSS_mb", "VmHWM_mb", "device_memory_used_mb", "device_gpu_utilization_percent")}
        save(out / "batch_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
