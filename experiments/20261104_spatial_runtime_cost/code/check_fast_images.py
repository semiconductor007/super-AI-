"""Public15 CPU RGB/PTS/gray identity and fixed ABBA component timing only."""
from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DEPS = Path.home() / "AppData/Local/Temp/codex-github-ssh-20261002"
sys.path.append(str(DEPS / "event-pilot-deps"))
sys.path.append(str(DEPS / "e06-segmentation-env310/Lib/site-packages"))
PACKAGE = EXP / "versions/v001/participant/pingpang"
FRAMEWORK = ROOT / "experiments/20261103_heads_runtime_and_3d/versions/heads_runtime_v001/participant/pingpang"
sys.path[:0] = [str(PACKAGE), str(FRAMEWORK)]
import av
import cv2
import numpy as np
import participant
if str(PACKAGE / "participant") not in participant.__path__:
    participant.__path__.insert(0, str(PACKAGE / "participant"))
from participant.event_expert_fusion_v001.solution import decoded_frames as parent_frames
from participant.event_runtime_fast_v001.spatial_solution import decoded_frames as fast_frames

PUBLIC = ROOT / "experiments/20261103_public15_baseline_prepare"
INDEX = PUBLIC / "data/public15_native_index_v001.json"
INDEX_SHA = "c92019b0e875ee300c4b8171833f02b050393a7a1dd612981ffc3e969faad97b"
SERVER = ROOT / "experiments/20261104_event_expert_fusion/runs/server_full_runtime_v001/collection_20261104T131305199550Z/extracted/runs/public15_v001/SPATIAL/event_expert_fusion"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def one_video(clip, iterator):
    rows, sequence = [], hashlib.sha256()
    decode_seconds = gray_seconds = audit_seconds = 0.
    begin = time.perf_counter()
    try:
        while True:
            tick = time.perf_counter()
            try:
                item = next(iterator)
            except StopIteration:
                decode_seconds += time.perf_counter()-tick
                break
            decode_seconds += time.perf_counter()-tick
            fid, pts, rgb = item["frame_id"], item["pts_seconds"], item["rgb"]
            if (fid != len(rows) or fid >= clip["frame_count"] or
                    abs(pts-clip["pts_seconds"][fid]) > 1e-9 or rgb.dtype != np.uint8 or
                    rgb.shape != (clip["height"], clip["width"], 3)):
                raise ValueError("Original native PTS/frame/size identity differs")
            tick = time.perf_counter()
            gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540))
            gray_seconds += time.perf_counter()-tick
            tick = time.perf_counter()
            raw_bytes = rgb.tobytes(order="C")
            sequence.update(raw_bytes)
            rows.append(dict(frame_id=fid, pts_seconds=pts,
                rgb_sha256=hashlib.sha256(raw_bytes).hexdigest(),
                gray_sha256=hashlib.sha256(gray.tobytes()).hexdigest()))
            audit_seconds += time.perf_counter()-tick
    finally:
        iterator.close()
    if len(rows) != clip["frame_count"]:
        raise ValueError("Incomplete decoded sequence")
    return rows, dict(video_id=clip["video_id"], frames=len(rows),
        decoder_next_seconds=decode_seconds, cvtcolor_resize_all_frames_seconds=gray_seconds,
        identity_copy_hash_seconds=audit_seconds, component_wall_seconds=time.perf_counter()-begin,
        rgb_sequence_sha256=sequence.hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(completed=False, pid=os.getpid(), started_utc=datetime.now(timezone.utc).isoformat(),
        command=[sys.executable, *sys.argv], arms=[], environment=dict(python=sys.version,
        pyav=av.__version__, ffmpeg_libraries=av.library_versions, numpy=np.__version__, opencv=cv2.__version__),
        limits="Local NumPy/OpenCV/FFmpeg may differ from server. This is CPU component identity/cost, not official inferenceFPS or model/evidence equivalence.",
        model_calls=0, event_scoring_runs=0, training_runs=0, ssh_connections=0, protected33_used=False)
    begin = time.perf_counter()
    try:
        if sha(INDEX) != INDEX_SHA:
            raise ValueError("Fixed official public15 index changed")
        index = json.loads(INDEX.read_text(encoding="utf-8"))
        clips = index["clips"]
        if index["video_count"] != 15 or index["frame_count"] != 2109 or not index["not_native15_development_subset"]:
            raise ValueError("Expected original public15/2109 only")
        for clip in clips:
            path = PUBLIC / "cache/public15" / clip["path"]
            if path.stat().st_size != clip["media_bytes"] or sha(path) != clip["media_sha256"]:
                raise ValueError("Fixed public media changed")
        cv2.setNumThreads(1)
        report["input_index_sha256"] = INDEX_SHA
        sources = [Path(__file__), PACKAGE / "participant/event_expert_fusion_v001/solution.py",
            PACKAGE / "participant/event_runtime_fast_v001/spatial_solution.py",
            PACKAGE / "participant/reference_native_evidence_v001/evidence.py"]
        report["source_sha256"] = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
        baseline = {}
        for arm, factory in (("A1", parent_frames), ("B1", fast_frames), ("B2", fast_frames), ("A2", parent_frames)):
            started = time.perf_counter()
            results = []
            with (args.output / (arm + "_frames.jsonl")).open("x", encoding="utf-8") as stream:
                for clip in clips:
                    vid = clip["video_id"]
                    rows, costs = one_video(clip, factory(PUBLIC / "cache/public15" / clip["path"]))
                    if arm == "A1":
                        baseline[vid] = rows
                    elif rows != baseline[vid]:
                        raise ValueError(f"{arm}/{vid}: nativePTS, RGB or grayscale bytes changed")
                    old = json.loads((SERVER / (vid + ".json")).read_text(encoding="utf-8"))
                    costs["previous_server_cpu_rgb_identity"] = costs["rgb_sequence_sha256"] == old["spatial_rgb_sequence_sha256"]
                    for row in rows:
                        stream.write(json.dumps(dict(video_id=vid, **row), separators=(",", ":"))+"\n")
                    results.append(costs)
            summary = dict(arm=arm, frames=sum(r["frames"] for r in results),
                all_native_pts_rgb_and_gray_exact=True, measured_wall_seconds=time.perf_counter()-started,
                previous_server_cpu_rgb_all_exact=all(r["previous_server_cpu_rgb_identity"] for r in results),
                videos=results)
            for key in ("decoder_next_seconds", "cvtcolor_resize_all_frames_seconds", "identity_copy_hash_seconds", "component_wall_seconds"):
                summary[key] = sum(r[key] for r in results)
            report["arms"].append(summary)
            save(args.output / "report.json", report)
            print(json.dumps({k: summary[k] for k in ("arm", "frames", "decoder_next_seconds", "identity_copy_hash_seconds", "previous_server_cpu_rgb_all_exact")}), flush=True)
        report.update(completed=True, exit_code=0, exact_local_identity=True)
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-begin)
        save(args.output / "report.json", report)
        (args.output / "exit_code.txt").write_text(str(report.get("exit_code", 1))+"\n", encoding="ascii")


if __name__ == "__main__":
    raise SystemExit(main())
