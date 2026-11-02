"""Prepared bounded S0/P1 acceptance: official CPU decoder + TensorRT models.

Default only verifies local assets and writes a plan. --execute is required for
GPU work. No SSH, instance management, framework mutation, training, or scoring.
Run in a persistent server session after reading current server AGENTS/STATUS.
"""
from __future__ import annotations

import argparse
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
import zipfile

RUNTIME_MANIFEST_SHA = "f2159d180ca24231506c68800ad117ed7f7b746f921edee91a29e4b88714413f"
INPUT_MANIFEST_SHA = "fea79df3b37ce37cd8c5adfc33193233a7369909f5d810fd68bff3f4d96dcbce"
NATIVE_INDEX_SHA = "dd3d02fc01320613658080e2402fcdf67df54e93d44d03e4c75975dd712cf90e"
DEVELOPMENT_SHA = "9cfc47ae2259a09e45fe62d9891cbbEafdbad6d6fca5eb9d58d8c54b28b32a5f".lower()
PROTECTED_SHA = "891cfe5d8ae10316e0709be46a343b7c0fe4fac7e16984c7dacb06271388c117"
PROFILES = {
    "native15": {"manifest_sha256": INPUT_MANIFEST_SHA, "index_sha256": NATIVE_INDEX_SHA, "videos": 15, "frames": 3133, "purpose": "bounded engineering acceptance on already exposed original-train88 videos"},
    "native121": {"manifest_sha256": "5e9a48240e84f5bbde8ed021812a5d05130afa9e4593b1bd46f96747dc4b7ac3", "index_sha256": "68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81", "videos": 121, "frames": 19778, "purpose": "development baseline on full allowed121; no full-video F1 or independent-test claim"},
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def exact_hash(path, expected):
    actual = sha(path)
    if actual != expected:
        raise ValueError(f"SHA mismatch: {path}: {actual}")


def assets(a):
    profile = PROFILES[a.profile]
    if not profile["manifest_sha256"] or not profile["index_sha256"]:
        raise ValueError(f"Profile {a.profile} is not sealed yet")
    exact_hash(a.version / "runtime_manifest.json", RUNTIME_MANIFEST_SHA)
    manifest = json.loads((a.version / "runtime_manifest.json").read_text(encoding="utf-8"))
    runtime = a.version / "participant"
    actual_paths = {p.relative_to(runtime).as_posix() for p in runtime.rglob("*") if p.is_file()}
    if actual_paths != {v["path"] for v in manifest["files"]}:
        raise ValueError("Runtime file set mismatch (use PYTHONDONTWRITEBYTECODE=1)")
    for row in manifest["files"]:
        exact_hash(runtime / row["path"], row["sha256"])
    exact_hash(a.input / "manifest.json", profile["manifest_sha256"])
    exact_hash(a.native_index, profile["index_sha256"])
    index = json.loads(a.native_index.read_text(encoding="utf-8"))
    input_rows = json.loads((a.input / "manifest.json").read_text(encoding="utf-8"))["videos"]
    exact_hash(a.development_ids, DEVELOPMENT_SHA)
    exact_hash(a.protected_ids, PROTECTED_SHA)
    dev = json.loads(a.development_ids.read_text(encoding="utf-8"))["video_ids"]
    protected = json.loads(a.protected_ids.read_text(encoding="utf-8"))["video_ids"]
    if len(dev) != 121 or len(protected) != 33 or set(dev) & set(protected):
        raise ValueError("Expected disjoint 121 development / 33 evaluation ID lists")
    if len(index["clips"]) != profile["videos"] or len(input_rows) != profile["videos"] or sum(v["n_frames"] for v in input_rows) != profile["frames"]:
        raise ValueError(f"Input size differs from sealed profile {a.profile}")
    for row, clip in zip(input_rows, index["clips"]):
        if row["video_id"] != clip["clip_id"] or row["path"] != clip["path"] or row["n_frames"] != clip["frame_count"]:
            raise ValueError("Input and native PTS index mismatch")
        source_id = clip.get("source_video_id", clip.get("source_train88_id"))
        if source_id not in dev or source_id in protected:
            raise ValueError("Input is outside allowed development IDs")
        path = (a.input / clip["path"]).resolve()
        path.relative_to(a.input.resolve())
        exact_hash(path, clip["media_sha256"])
    return runtime, index, manifest


def command(cmd, log, timeout, env=None, on_start=None):
    started = time.monotonic()
    with log.open("w", encoding="utf-8") as out:
        out.write(json.dumps({"command": cmd}, ensure_ascii=False) + "\n")
        out.flush()
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env, start_new_session=True)
        if on_start is not None:
            on_start(proc.pid)
        try:
            rc = proc.wait(timeout=timeout)
        except BaseException as exc:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            if not isinstance(exc, subprocess.TimeoutExpired):
                raise
            rc = 124
    return {"command": cmd, "pid": proc.pid, "exit_code": rc, "wall_seconds": time.monotonic() - started, "log": log.name}


def media_preflight(a, index):
    import av
    rows = []
    for clip in index["clips"]:
        values = []
        with av.open(str(a.input / clip["path"])) as video:
            for frame in video.decode(video.streams.video[0]):
                if frame.pts is None or frame.time_base is None:
                    raise ValueError(f"Missing native PTS: {clip['clip_id']}")
                pts = float(frame.pts * frame.time_base)
                if not math.isfinite(pts) or values and pts <= values[-1]:
                    raise ValueError(f"Invalid native PTS: {clip['clip_id']}")
                if frame.width != clip["width"] or frame.height != clip["height"]:
                    raise ValueError(f"Dimensions changed: {clip['clip_id']}")
                values.append(pts)
        if len(values) != clip["frame_count"] or any(abs(x - y) > 1e-9 for x, y in zip(values, clip["pts_seconds"])):
            raise ValueError(f"Native frames / PTS differ: {clip['clip_id']}")
        rows.append({"video_id": clip["clip_id"], "frames": len(values), "width": clip["width"], "height": clip["height"], "native_pts_match": True, "first_pts": values[0], "last_pts": values[-1], "source_gaps": clip["source_pts_gaps"]})
    return {"pyav_version": av.__version__, "rows": rows, "fps_admission_filter": None}


def validate_arm(status, index):
    videos = status.get("videos", [])
    expected = {v["clip_id"]: v["frame_count"] for v in index["clips"]}
    if len(videos) != len(expected) or {v["video_id"] for v in videos} != set(expected):
        raise ValueError("Missing or duplicate video results")
    if status.get("status") != "ok" or status.get("validation", {}).get("n_errors") != 0:
        raise ValueError("Official runner or prediction schema failed")
    for row in videos:
        if row.get("status") != "ok" or row.get("frames") != expected[row["video_id"]] or row.get("cpu_fallback"):
            raise ValueError("Incomplete frame processing or unexpected fallback")
    if status.get("solution_info", {}).get("backend") not in ("tensorrt_built", "tensorrt_cached"):
        raise ValueError("Model backend was not TensorRT")
    return {"timing": status["timing"], "performance": status["performance"], "sum_decode_sec": sum(v["decode_sec"] for v in videos), "sum_solution_sec": sum(v["solution_sec"] for v in videos), "sum_write_sec": sum(v["write_sec"] for v in videos), "model_backend": status["solution_info"]["backend"], "frames": sum(v["frames"] for v in videos), "predictions": sum(v["predictions"] for v in videos)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", type=Path, required=True)
    ap.add_argument("--profile", choices=tuple(PROFILES), default="native15")
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--native-index", type=Path, required=True)
    ap.add_argument("--development-ids", type=Path, required=True)
    ap.add_argument("--protected-ids", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--server-root", type=Path, default=Path("/mnt/storage"))
    ap.add_argument("--timeout-sec", type=int, default=3600)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    if sys.platform == "linux":
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    for key in ("version", "input", "native_index", "development_ids", "protected_ids", "output", "server_root"):
        setattr(a, key, getattr(a, key).resolve())
    a.output.mkdir(parents=True, exist_ok=False)
    (a.output / "batch.pid").write_text(str(os.getpid()) + "\n", encoding="utf-8")
    start = time.monotonic()
    report = {"execute_requested": a.execute, "profile": a.profile, "completed": False, "model_runs": 0, "decoder": "official unchanged CPU/PyAV", "model_backend": "TensorRT", "training_runs": 0, "labels_read": False, "gpu_decoder_gate": {"status": "not_passed", "reason": "Earlier unchanged GPU decoder produced 123 frames for a 119-frame native clip; this batch explicitly uses CPU decoding. It is not GPU-decode acceptance."}, "argv": sys.argv, "runner_sha256": sha(Path(__file__)), "python": sys.executable, "arms": []}
    rc = 1
    try:
        runtime, index, manifest = assets(a)
        profile = PROFILES[a.profile]
        report["asset_verification"] = {"runtime_files": len(manifest["files"]), "runtime_manifest_sha256": RUNTIME_MANIFEST_SHA, "native_index_sha256": profile["index_sha256"], "input_manifest_sha256": profile["manifest_sha256"], "development_list_sha256": sha(a.development_ids), "protected_list_sha256": sha(a.protected_ids), "all_input_video_sha256_verified": True, "videos": profile["videos"], "frames_each_arm": profile["frames"], "purpose": profile["purpose"]}
        probe = Path(__file__).with_name("baseline_inference_probe.py")
        commands = {name: [sys.executable, "-B", str(probe), "--project", str(runtime / "pingpang"), "--probe-output", str(a.output / name), "--input", str(a.input), "--output", str(a.output / name), "--solution", entry, "--decoder", "cpu", "--timeout-sec", str(a.timeout_sec)] for name, entry in (("S0", "participant.official_entry:Solution"), ("S1", "participant.p1_entry:Solution"))}
        report["probe_sha256"] = sha(probe)
        save(a.output / "plan.json", {"commands": commands, "gpu_model_work_only_with_execute": True, "arm_order": ["S0", "S1"], "engine_cache": "S0 cold build frozen then copied by SHA into S1 separate output; S1 must load cached unchanged engine", "speed_scope": "Diagnostic probe logging included; S0 cold / S1 warm prepare cannot establish P1 overhead", "scope": report["asset_verification"]})
        if not a.execute:
            report.update({"completed": True, "status": "plan_only_assets_verified", "speed_claim": None})
            rc = 0
        else:
            if sys.platform != "linux":
                raise RuntimeError("GPU execution is prepared for the official Linux server only")
            for name in ("AGENTS.md", "STATUS.md"):
                data = (a.server_root / name).read_text(encoding="utf-8")
                (a.output / ("server_" + name)).write_text(data, encoding="utf-8")
            env = os.environ.copy()
            for key in ("SOLUTION", "DECODER", "PINGPANG_BALL_ONNX", "PYTHONPATH"):
                env.pop(key, None)
            env.update({"PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1", "PINGPANG_BACKEND": "tensorrt"})
            checks = [["nvidia-smi", "-L"], ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]]
            for task in ("pingpang", "basketball"):
                checks.extend([[sys.executable, "-B", str(runtime / task / "integrity.py"), "--verify"], [sys.executable, "-B", str(runtime / task / "scripts/check_env.py")]])
            report["preflight"] = []
            for number, cmd in enumerate(checks):
                item = command(cmd, a.output / f"preflight_{number:02d}.log", 180, env)
                report["preflight"].append(item)
                if item["exit_code"]:
                    raise RuntimeError(f"Required preflight failed: {cmd}")
                if number == 1:
                    text = (a.output / item["log"]).read_text(encoding="utf-8").splitlines()[1:]
                    if any(line.strip() for line in text):
                        raise RuntimeError("GPU already has compute tasks; inspect ownership before running")
            pts_start = time.monotonic()
            media = media_preflight(a, index)
            report["native_media_preflight_seconds"] = time.monotonic() - pts_start
            save(a.output / "native_media_preflight.json", media)
            for name, cmd in commands.items():
                (a.output / name).mkdir()
                if name == "S1":
                    cache0 = a.output / "S0/trt_cache"
                    engine_rows = [{"path": p.relative_to(cache0).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size} for p in cache0.rglob("*.engine")]
                    if len(engine_rows) != 1:
                        raise ValueError("Expected exactly one official ball engine from S0")
                    for engine in engine_rows:
                        target = a.output / "S1/trt_cache" / engine["path"]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(cache0 / engine["path"], target)
                        exact_hash(target, engine["sha256"])
                    report["frozen_shared_engine"] = engine_rows
                arm = {"name": name, "status": "preparing", "command": cmd}
                report["arms"].append(arm)
                def launched(pid):
                    arm.update(pid=pid, status="running")
                    report["model_runs"] += 1
                    save(a.output / "batch_status.json", report)
                item = command(cmd, a.output / name / "console.log", a.timeout_sec + 300, env, on_start=launched)
                (a.output / name / "exit_code.txt").write_text(str(item["exit_code"]) + "\n", encoding="utf-8")
                arm.update(item, status="finished")
                if item["exit_code"]:
                    raise RuntimeError(f"{name} runner failed; failed artifacts preserved")
                status = json.loads((a.output / name / "run_status.json").read_text(encoding="utf-8"))
                report["arms"][-1]["verified"] = validate_arm(status, index)
                report["arms"][-1]["predictions_sha256"] = sha(a.output / name / "predictions.jsonl")
                probe_status = json.loads((a.output / name / "probe_summary.json").read_text(encoding="utf-8"))
                if probe_status["official_run_exit"] != 0 or probe_status["calls"] != {"__prepare_warmup__": 1, **{v["clip_id"]: v["frame_count"] for v in index["clips"]}}:
                    raise ValueError("Raw detector probe has missing or duplicate calls")
                exact_hash(a.output / name / "probe_raw_ball.jsonl", probe_status["raw_ball_sha256"])
                report["arms"][-1]["probe"] = probe_status
                if name == "S1":
                    for clip in index["clips"]:
                        receipt = probe_status["native_time_receipts"].get(clip["clip_id"], {})
                        if receipt.get("native_pts_count") != clip["frame_count"] or receipt.get("video_pts_index_count") != clip["frame_count"] or receipt.get("sources") != ["actual_video_pts_pyav"] or receipt.get("fps_estimation_used") is not False:
                            raise ValueError("P1 runtime native PTS receipt incomplete or invalid")
                    if status["solution_info"]["backend"] != "tensorrt_cached" or status["timing"]["engine_build_sec"] != 0:
                        raise ValueError("S1 rebuilt rather than loaded the frozen S0 engine")
                    for engine in report["frozen_shared_engine"]:
                        for arm in ("S0", "S1"):
                            exact_hash(a.output / arm / "trt_cache" / engine["path"], engine["sha256"])
                    same = probe_status["raw_ball_sha256"] == report["arms"][0]["probe"]["raw_ball_sha256"]
                    report["raw_ball_stream_identical"] = same
                    if not same:
                        raise ValueError("S0/S1 raw detector streams differ; paired algorithm comparison invalid")
                save(a.output / "batch_status.json", report)
            assets(a)  # detect mutation of runtime or media during execution
            report.update({"completed": True, "status": "cpu_decode_gpu_model_acceptance_complete", "joint_basketball_runtime_acceptance": "not_run; basketball integrity/environment checked only", "independent_generalization_claimed": False})
            rc = 0
    except (Exception, KeyboardInterrupt):
        report["error"] = traceback.format_exc()
        report["status"] = "failed_preserved"
        for arm in report["arms"]:
            if arm.get("status") == "running":
                arm["status"] = "interrupted_or_failed"
    finally:
        report["whole_batch_wall_seconds"] = time.monotonic() - start
        report["exit_code"] = rc
        save(a.output / "batch_status.json", report)
        (a.output / "exit_code.txt").write_text(str(rc) + "\n", encoding="utf-8")
        # Export only small evidence; engines/models/raw videos stay on server.
        export_rows = []
        with zipfile.ZipFile(a.output / "evidence.zip", "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(a.output.rglob("*")):
                if path.is_file() and "trt_cache" not in path.parts and path.suffix in (".json", ".jsonl", ".log", ".txt", ".pid", ".md") and path.stat().st_size <= 5 * 1024 * 1024:
                    rel = path.relative_to(a.output).as_posix()
                    archive.write(path, rel)
                    export_rows.append({"path": rel, "sha256": sha(path), "bytes": path.stat().st_size})
            archive.writestr("EVIDENCE_MANIFEST.json", json.dumps({"files": export_rows}, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(a.output / "evidence.zip") as archive:
            if archive.testzip() is not None:
                raise ValueError("Evidence ZIP CRC failed")
            for row in export_rows:
                if hashlib.sha256(archive.read(row["path"])).hexdigest() != row["sha256"]:
                    raise ValueError("Evidence ZIP content SHA mismatch")
        save(a.output / "evidence_receipt.json", {"archive": "evidence.zip", "sha256": sha(a.output / "evidence.zip"), "members_verified": len(export_rows), "crc_verified": True, "files": export_rows})
        print(json.dumps({"status": report["status"], "exit_code": rc, "model_runs": report["model_runs"], "output": str(a.output), "error": report.get("error")}, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
