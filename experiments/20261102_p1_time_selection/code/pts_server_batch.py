"""Bounded, diagnostic ABBA comparison; defaults to asset checks and plan only.

Uses the unchanged official CPU video decoder and fixed TensorRT ball model.
No SSH, training, labels, default replacement, or instance management.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback
from types import SimpleNamespace
import zipfile

from baseline_server_batch import (command, exact_hash, media_preflight, save,
                                   sha, validate_arm)

ORDER = ("A1", "B1", "B2", "A2")
ENTRIES = {"A": "participant.p1_entry:Solution",
           "B": "participant.p1_pts_parallel:Solution"}
ENGINE_REL = "8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine"
ENGINE_SHA = "ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a"


def verify_assets(a):
    protocol = json.loads(a.protocol.read_text(encoding="utf-8"))
    exact_hash(a.version / "runtime_manifest.json", protocol["runtime_manifest_sha256"])
    exact_hash(a.parent_manifest, protocol["parent_manifest_sha256"])
    manifest = json.loads((a.version / "runtime_manifest.json").read_text(encoding="utf-8"))
    parent = json.loads(a.parent_manifest.read_text(encoding="utf-8"))
    runtime = a.version / "participant"
    rows = manifest["files"]
    current = {r["path"]: r["sha256"] for r in rows}
    if len(current) != 57 or len(rows) != 57 or len(parent["files"]) != 54:
        raise ValueError("Expected exactly 54 unchanged parent files + 3 additions")
    parent_map = {r["path"]: r["sha256"] for r in parent["files"]}
    if any(current.get(p) != h for p, h in parent_map.items()):
        raise ValueError("Parent runtime file changed")
    additions = {"pingpang/participant/native_time_parallel.py",
                 "pingpang/participant/p1_pts_parallel.py",
                 "basketball/participant/p1_pts_parallel.py"}
    if set(current) - set(parent_map) != additions:
        raise ValueError("Unexpected runtime addition")
    if {p.relative_to(runtime).as_posix() for p in runtime.rglob("*") if p.is_file()} != set(current):
        raise ValueError("Runtime file inventory changed")
    for r in rows:
        exact_hash(runtime / r["path"], r["sha256"])
    for path, field in ((a.input / "manifest.json", "input_manifest_sha256"),
                        (a.native_index, "native_index_sha256"),
                        (a.development_ids, "development_ids_sha256"),
                        (a.protected_ids, "protected_ids_sha256")):
        exact_hash(path, protocol[field])
    dev = set(json.loads(a.development_ids.read_text(encoding="utf-8"))["video_ids"])
    protected = set(json.loads(a.protected_ids.read_text(encoding="utf-8"))["video_ids"])
    index = json.loads(a.native_index.read_text(encoding="utf-8"))
    videos = json.loads((a.input / "manifest.json").read_text(encoding="utf-8"))["videos"]
    if len(dev) != 121 or len(protected) != 33 or dev & protected:
        raise ValueError("Data-use lists do not define disjoint 121/33")
    if len(videos) != 121 or len(index["clips"]) != 121 or sum(c["frame_count"] for c in index["clips"]) != 19778:
        raise ValueError("Native121 dimensions changed")
    if {c["clip_id"] for c in index["clips"]} != dev:
        raise ValueError("Input does not equal the allowed development pool")
    for row, clip in zip(videos, index["clips"]):
        if row["video_id"] != clip["clip_id"] or row["path"] != clip["path"] or row["n_frames"] != clip["frame_count"]:
            raise ValueError("Input manifest and native index disagree")
        if clip.get("source_video_id", clip.get("source_train88_id")) not in dev:
            raise ValueError("Protected/unknown source ID")
        path = (a.input / clip["path"]).resolve()
        path.relative_to(a.input)
        exact_hash(path, clip["media_sha256"])
    for name, expected in protocol["support_sha256"].items():
        exact_hash(Path(__file__).with_name(name), expected)
    return runtime, index, protocol


def check_probe(probe, index, arm):
    expected = {"__prepare_warmup__": 1, **{c["clip_id"]: c["frame_count"] for c in index["clips"]}}
    if probe["official_run_exit"] != 0 or probe["calls"] != expected:
        raise ValueError("Missing or duplicate raw detector calls")
    if set(probe["native_time_receipts"]) != {c["clip_id"] for c in index["clips"]}:
        raise ValueError("Native-time receipt inventory mismatch")
    for clip in index["clips"]:
        r = probe["native_time_receipts"][clip["clip_id"]]
        if (r["native_pts_count"] != clip["frame_count"] or
                r["video_pts_index_count"] != clip["frame_count"] or
                r["sources"] != ["actual_video_pts_pyav"] or r["fps_estimation_used"] is not False):
            raise ValueError("PTS contract differs from baseline")
        if arm.startswith("B") and (r.get("pts_parallel_used") is not True or
                                    r.get("pts_parallel_threads_requested") != 2 or
                                    r.get("pts_parallel_fallback") is not None):
            raise ValueError("Native121 candidate did not use the predeclared AUTO2 path")


def candidate_pts_preflight(a, runtime, index):
    """Check target-environment AUTO2 decoded PTS before any model run."""
    sys.path.insert(0, str(runtime / "pingpang"))
    from participant.native_time_parallel import ParallelNativeTime
    receipts = []
    for clip in index["clips"]:
        source = ParallelNativeTime(SimpleNamespace(input_dir=a.input),
                                    SimpleNamespace(path=clip["path"], n_frames=clip["frame_count"]))
        source.resolve({"frame_id": 0, "pts": None})
        if source.file_pts != clip["pts_seconds"] or not source.parallel_used or source.parallel_fallback is not None:
            raise ValueError("AUTO2 PTS differ or fallback occurred in the actual server environment")
        receipts.append({"video_id": clip["clip_id"], "all_pts_exact": True,
                         "frame_count": len(source.file_pts), "receipt": source.receipt()})
    return {"model_runs": 0, "frames": 19778, "videos": receipts}


def main():
    ap = argparse.ArgumentParser()
    for key in ("version", "parent-manifest", "protocol", "input", "native-index",
                "development-ids", "protected-ids", "output", "server-root", "engine-cache"):
        ap.add_argument("--" + key, required=True, type=Path)
    ap.add_argument("--timeout-sec", type=int, default=900)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    for key, value in vars(a).items():
        if isinstance(value, Path):
            setattr(a, key, value.resolve())
    a.output.mkdir(parents=True, exist_ok=False)
    if sys.platform == "linux":
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    (a.output / "batch.pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    started = time.monotonic()
    report = {"completed": False, "execute_requested": a.execute, "argv": sys.argv,
              "runner_sha256": sha(Path(__file__)), "protocol_sha256": sha(a.protocol),
              "training_runs": 0, "model_runs": 0, "labels_read": False,
              "arm_order": list(ORDER), "arms": [], "decoder": "unchanged official CPU/PyAV",
              "model_backend": "fixed TensorRT engine", "official_gpu_decode_acceptance": False,
              "speed_scope": "diagnostic ABBA with identical raw-ball logging; not official submission FPS",
              "peak_gpu_memory": "not_measured", "peak_process_rss": "not_measured_by_this_probe"}
    rc = 1
    try:
        runtime, index, protocol = verify_assets(a)
        probe_path = Path(__file__).with_name("pts_inference_probe.py")
        commands = {arm: [sys.executable, "-B", str(probe_path), "--project", str(runtime / "pingpang"),
                         "--probe-output", str(a.output / arm), "--input", str(a.input),
                         "--output", str(a.output / arm), "--solution", ENTRIES[arm[0]],
                         "--decoder", "cpu", "--timeout-sec", str(a.timeout_sec)] for arm in ORDER}
        save(a.output / "plan.json", {"commands": commands, "protocol": protocol,
             "engine_source": str(a.engine_cache / ENGINE_REL), "engine_sha256": ENGINE_SHA,
             "cold_engine_build_permitted": False, "model_work_requires_execute": True})
        if not a.execute:
            report.update(completed=True, status="plan_only_assets_verified")
            rc = 0
        else:
            if sys.platform != "linux":
                raise RuntimeError("Execution requires the existing official Linux GPU environment")
            for name in ("AGENTS.md", "STATUS.md"):
                shutil.copyfile(a.server_root / name, a.output / ("server_" + name))
            exact_hash(a.engine_cache / ENGINE_REL, ENGINE_SHA)
            env = os.environ.copy()
            for key in ("SOLUTION", "DECODER", "PINGPANG_BALL_ONNX", "PYTHONPATH"):
                env.pop(key, None)
            env.update(PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PINGPANG_BACKEND="tensorrt")
            checks = [["nvidia-smi", "-L"], ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]]
            for task in ("pingpang", "basketball"):
                checks += [[sys.executable, "-B", str(runtime / task / "integrity.py"), "--verify"],
                           [sys.executable, "-B", str(runtime / task / "scripts/check_env.py")]]
            checks.append([sys.executable, "-B", str(Path(__file__).with_name("pts_engine_preflight.py")),
                           "--project", str(runtime / "pingpang"), "--cache", str(a.engine_cache)])
            report["preflight"] = []
            for number, cmd in enumerate(checks):
                result = command(cmd, a.output / f"preflight_{number:02d}.log", 180, env)
                report["preflight"].append(result)
                if result["exit_code"]:
                    raise RuntimeError("Required environment/integrity check failed")
                if number == 1 and any(line.strip() for line in (a.output / result["log"]).read_text(encoding="utf-8").splitlines()[1:]):
                    raise RuntimeError("GPU is occupied; inspect ownership before continuing")
            save(a.output / "native_media_preflight.json", media_preflight(a, index))
            save(a.output / "candidate_pts_preflight.json", candidate_pts_preflight(a, runtime, index))
            for arm_name in ORDER:
                folder = a.output / arm_name
                folder.mkdir()
                engine = folder / "trt_cache" / ENGINE_REL
                engine.parent.mkdir(parents=True)
                shutil.copyfile(a.engine_cache / ENGINE_REL, engine)
                exact_hash(engine, ENGINE_SHA)
                arm = {"name": arm_name, "status": "preparing"}
                report["arms"].append(arm)
                def on_start(pid):
                    arm.update(pid=pid, status="running")
                    report["model_runs"] += 1
                    save(a.output / "batch_status.json", report)
                result = command(commands[arm_name], folder / "console.log", a.timeout_sec + 120, env, on_start)
                (folder / "exit_code.txt").write_text(str(result["exit_code"]) + "\n", encoding="utf-8")
                arm.update(result, status="finished")
                if result["exit_code"]:
                    raise RuntimeError("Arm failed; no remaining arms will be started")
                status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
                arm["verified"] = validate_arm(status, index)
                if status["solution_info"]["backend"] != "tensorrt_cached" or status["timing"]["engine_build_sec"] != 0:
                    raise ValueError("All arms must load the fixed existing engine without rebuild")
                exact_hash(engine, ENGINE_SHA)
                probe = json.loads((folder / "probe_summary.json").read_text(encoding="utf-8"))
                check_probe(probe, index, arm_name)
                exact_hash(folder / "probe_raw_ball.jsonl", probe["raw_ball_sha256"])
                arm.update(probe=probe, predictions_sha256=sha(folder / "predictions.jsonl"))
                first = report["arms"][0]
                if arm["predictions_sha256"] != first["predictions_sha256"] or probe["raw_ball_sha256"] != first["probe"]["raw_ball_sha256"]:
                    raise ValueError("Predictions or detector stream changed; equivalence gate failed")
                save(a.output / "batch_status.json", report)
            verify_assets(a)
            a_mean = sum(x["verified"]["timing"]["infer_sec"] for x in report["arms"] if x["name"].startswith("A")) / 2
            b_mean = sum(x["verified"]["timing"]["infer_sec"] for x in report["arms"] if x["name"].startswith("B")) / 2
            report.update(completed=True, status="diagnostic_abba_complete", raw_ball_stream_identical=True,
                          predictions_identical=True, infer_mean_seconds={"A": a_mean, "B": b_mean},
                          measured_infer_reduction_fraction=1-b_mean/a_mean)
            rc = 0
    except (Exception, KeyboardInterrupt):
        report.update(status="failed_preserved", error=traceback.format_exc())
    finally:
        report.update(exit_code=rc, whole_batch_wall_seconds=time.monotonic()-started)
        save(a.output / "batch_status.json", report)
        (a.output / "exit_code.txt").write_text(str(rc) + "\n", encoding="utf-8")
        records = []
        with zipfile.ZipFile(a.output / "evidence.zip", "x", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(a.output.rglob("*")):
                if path.is_file() and "trt_cache" not in path.parts and path.suffix in (".json", ".jsonl", ".log", ".txt", ".pid", ".md") and path.stat().st_size <= 5*1024*1024:
                    rel = path.relative_to(a.output).as_posix()
                    archive.write(path, rel)
                    records.append({"path": rel, "sha256": sha(path), "bytes": path.stat().st_size})
            archive.writestr("EVIDENCE_MANIFEST.json", json.dumps({"files": records}, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(a.output / "evidence.zip") as archive:
            if archive.testzip() or any(hashlib.sha256(archive.read(r["path"])).hexdigest() != r["sha256"] for r in records):
                raise ValueError("Evidence archive verification failed")
        save(a.output / "evidence_receipt.json", {"sha256": sha(a.output / "evidence.zip"), "files": records, "members": len(records)+1})
        print(json.dumps({k: report.get(k) for k in ("status", "completed", "model_runs", "error")}, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
