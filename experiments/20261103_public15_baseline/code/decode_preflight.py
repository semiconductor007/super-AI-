"""Public15 admission only: AUTO2 native PTS, then two GPU decodes per clip.

No ball inference. The diagnostic passthrough preserves timestamps and logs
integer PTS; it never substitutes timestamps in the unchanged official runner.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

from public15_server_batch import (ENGINE_REL, ENGINE_SHA, sha, save,
                                   verify_assets, contained)


def parse_showinfo(text, clip):
    """Require one ordered showinfo frame per native frame, without PTS shifts."""
    time_bases = re.findall(r"config in time_base:\s*(\d+/\d+)", text)
    if not time_bases or len(set(time_bases)) != 1:
        raise ValueError("Missing or changing showinfo time base")
    tb = Fraction(time_bases[0])
    rows = []
    for line in text.splitlines():
        if "showinfo" not in line:
            continue
        m = re.search(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:", line)
        if m:
            size = re.search(r"\bs:(\d+)x(\d+)\b", line)
            if not size or tuple(map(int, size.groups())) != (clip["width"], clip["height"]):
                raise ValueError("Passthrough dimensions differ")
            rows.append((int(m[1]), int(m[2])))
    if len(rows) != clip["frame_count"]:
        raise ValueError("Passthrough showinfo/native frame count differs")
    values = []
    for fid, (n, pts) in enumerate(rows):
        value = float(pts * tb)
        if n != fid or abs(value - clip["pts_seconds"][fid]) > 1e-9:
            raise ValueError(f"Passthrough native PTS/order differs at frame {fid}")
        if values and value <= values[-1]:
            raise ValueError("Passthrough PTS are not increasing")
        values.append(value)
    return {"time_base": str(tb), "pts_ticks": [p for _, p in rows],
            "pts_seconds": values, "maximum_native_pts_error_seconds":
            max(abs(a-b) for a, b in zip(values, clip["pts_seconds"]))}


def require_identical_sequence(official, passthrough, expected_count):
    if len(official) != expected_count or len(passthrough) != expected_count:
        raise ValueError("Official/passthrough frame count differs from native")
    if official != passthrough:
        first = next(i for i, (a, b) in enumerate(zip(official, passthrough)) if a != b)
        raise ValueError(f"Official/passthrough RGB frame sequence differs at {first}")


def passthrough_frames(path, clip, log):
    # Same hwaccel/output format as official iter_frames_gpu. copyts preserves
    # source start time; showinfo runs before muxer synchronization/resampling.
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "info", "-hwaccel", "cuda",
           "-copyts", "-i", str(path), "-vf", "showinfo", "-vsync", "0",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    save(log.with_suffix(".command.json"), {"command": cmd})
    size = clip["width"] * clip["height"] * 3
    hashes = []
    with log.open("wb") as err:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
        try:
            while True:
                frame = proc.stdout.read(size)
                if not frame:
                    break
                if len(frame) != size:
                    raise ValueError("Truncated passthrough RGB frame")
                hashes.append(hashlib.sha256(frame).hexdigest())
            rc = proc.wait()
            if rc:
                raise RuntimeError(f"Passthrough ffmpeg exit {rc}; see {log.name}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
    pts = parse_showinfo(log.read_text(encoding="utf-8", errors="replace"), clip)
    return hashes, pts


def decode_gate(bundle, output, index):
    project = bundle / "version/participant/pingpang"
    sys.path.insert(0, str(project))
    import av
    from core.decoder import decode_video
    from core.types import VideoMeta
    from participant.native_time_parallel import ParallelNativeTime
    manifest = json.loads((bundle / "input/manifest.json").read_text(encoding="utf-8"))
    by_id = {v["video_id"]: VideoMeta.from_entry(v) for v in manifest["videos"]}
    report = {"schema": "public15_decode_gate.v1", "completed": False,
              "model_inference_calls": 0, "pyav_version": av.__version__,
              "cpu_auto2_rows": [], "gpu_rows": [], "video_count": 15,
              "frame_count": 2109, "source_sha256": sha(Path(__file__)),
              "pts_tolerance_seconds": 1e-9, "rgb_match": "exact per-frame SHA256",
              "diagnostic_copyts_only": True, "fps_admission_filter": None}
    started = time.perf_counter()
    try:
        t = time.perf_counter()
        for clip in index["clips"]:
            native = ParallelNativeTime(SimpleNamespace(input_dir=str(bundle / "input")),
                                        by_id[clip["video_id"]])
            values = [native.resolve({"frame_id": fid, "pts": None})
                      for fid in range(clip["frame_count"])]
            if (not native.parallel_used or native.parallel_fallback is not None or
                    any(abs(a-b) > 1e-9 for a, b in zip(values, clip["pts_seconds"]))):
                raise ValueError(f"AUTO2 native PTS mismatch/fallback: {clip['video_id']}")
            report["cpu_auto2_rows"].append({"video_id": clip["video_id"],
                "native_pts_match": True, "receipt": native.receipt()})
            save(output / "decode_gate.json", report)
        report["cpu_auto2_precheck_seconds"] = time.perf_counter() - t
        t = time.perf_counter()
        for clip in index["clips"]:
            vid = clip["video_id"]
            path = contained(bundle / "input", clip["path"])
            official = []
            for fid, rgb in decode_video(by_id[vid], bundle / "input", "gpu"):
                if fid != len(official):
                    raise ValueError("Official decoder frame IDs are not contiguous")
                official.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            diagnostic, pts = passthrough_frames(path, clip, output / f"{vid}.showinfo.log")
            # Save actual evidence even when the strict sequence test fails.
            evidence = {"video_id": vid, "official_rgb_sha256": official,
                        "passthrough_rgb_sha256": diagnostic, "passthrough_pts": pts}
            save(output / f"{vid}.sequence.json", evidence)
            require_identical_sequence(official, diagnostic, clip["frame_count"])
            report["gpu_rows"].append({"video_id": vid, "frames": len(official),
                "all_frame_hashes_equal": True, "all_native_pts_match": True,
                "evidence_sha256": sha(output / f"{vid}.sequence.json")})
            save(output / "decode_gate.json", report)
        report["gpu_default_and_passthrough_seconds"] = time.perf_counter() - t
        report["completed"] = True
    except BaseException as error:
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        report["total_preflight_seconds"] = time.perf_counter() - started
        save(output / "decode_gate.json", report)


def engine_gate(bundle, output, engine_cache):
    sys.path.insert(0, str(bundle / "version/participant/pingpang"))
    from core.trt import expected_engine_path, TrtModel
    expected = expected_engine_path(engine_cache,
        bundle / "version/participant/pingpang/participant/weights/ball.onnx").resolve()
    frozen = contained(engine_cache, ENGINE_REL)
    if expected != frozen or sha(expected) != ENGINE_SHA:
        raise ValueError("Actual TensorRT/GPU/ONNX cache key or engine SHA mismatch")
    model = TrtModel(expected)  # No load_or_build and no infer call.
    if model.context is None or model.input_shape != (1, 9, 288, 512):
        raise ValueError("Engine context/input shape mismatch")
    save(output / "engine_gate.json", {"completed": True,
        "engine_sha256": ENGINE_SHA, "engine_path": str(expected),
        "input_shape": model.input_shape, "output_shape": model.output_shape,
        "model_inference_calls": 0, "engine_builds": 0,
        "load_or_build_called": False})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--mode", choices=("decode", "engine"), default="decode")
    ap.add_argument("--engine-cache", type=Path)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError("Preflight output already exists")
    a.output.mkdir(parents=True)
    try:
        bundle = a.bundle_root.resolve()
        _, index = verify_assets(bundle)
        if not a.execute:
            save(a.output / "plan.json", {"executed": False, "mode": a.mode})
            return 0
        if sys.platform != "linux":
            raise RuntimeError("GPU preflight execution is restricted to Linux server")
        if a.mode == "decode":
            decode_gate(bundle, a.output, index)
        else:
            if a.engine_cache is None:
                raise ValueError("Engine mode requires --engine-cache")
            engine_gate(bundle, a.output, a.engine_cache.resolve())
        return 0
    except BaseException as error:
        save(a.output / "failure.json", {"completed": False,
             "error": f"{type(error).__name__}: {error}", "traceback": traceback.format_exc()})
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
