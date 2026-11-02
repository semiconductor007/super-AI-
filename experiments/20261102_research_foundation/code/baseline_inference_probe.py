"""Diagnostic launcher: unchanged official run.py plus raw BallDetector results.

Only external monkey-patches add logging. Return values, inputs, runtime source,
and selected Solution entry are unchanged. Probe timings are not clean speed.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import runpy
import sys
import time


def main():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--project", required=True, type=Path)
    ap.add_argument("--probe-output", required=True, type=Path)
    a, rest = ap.parse_known_args()
    selected = argparse.ArgumentParser(add_help=False)
    selected.add_argument("--solution", required=True)
    entry, _ = selected.parse_known_args(rest)
    sys.path.insert(0, str(a.project.resolve()))
    module, cls = entry.solution.split(":", 1)
    solution_class = getattr(importlib.import_module(module), cls)
    from participant.ball_detector import BallDetector
    original_detect, original_reset = BallDetector.detect, solution_class.reset
    original_finish = solution_class.finish_video
    state = {"video_id": None, "frame_id": 0}
    counts = {}
    time_receipts = {}
    overhead = 0.0
    stream_hash = hashlib.sha256()
    path = a.probe_output / "probe_raw_ball.jsonl"
    a.probe_output.mkdir(parents=True, exist_ok=True)
    stream = path.open("xb")

    def detect(self, frame_rgb, width, height):
        nonlocal overhead
        result = original_detect(self, frame_rgb, width, height)
        t = time.perf_counter()
        row = {"video_id": state["video_id"], "input_frame_id": state["frame_id"], "width": width, "height": height, "detection": result}
        line = (json.dumps(row, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        stream.write(line)
        stream_hash.update(line)
        key = state["video_id"] or "__prepare_warmup__"
        counts[key] = counts.get(key, 0) + 1
        state["frame_id"] += 1
        overhead += time.perf_counter() - t
        return result

    def reset(self, video_meta):
        state.update(video_id=video_meta.video_id, frame_id=0)
        return original_reset(self, video_meta)

    def finish(self, video_meta):
        result = original_finish(self, video_meta)
        source = getattr(self, "time_source", None)
        time_receipts[video_meta.video_id] = source.receipt() if source is not None else {"available": False, "reason": "S0 has no NativeTime index"}
        return result

    BallDetector.detect, solution_class.reset, solution_class.finish_video = detect, reset, finish
    before = sys.argv
    code = 1
    try:
        sys.argv = [str(a.project / "run.py"), *rest]
        runpy.run_path(str(a.project / "run.py"), run_name="__main__")
        code = 0
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else 1
    finally:
        sys.argv = before
        BallDetector.detect, solution_class.reset, solution_class.finish_video = original_detect, original_reset, original_finish
        stream.close()
        (a.probe_output / "probe_summary.json").write_text(json.dumps({"launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), "raw_ball_sha256": stream_hash.hexdigest(), "calls": counts, "logging_overhead_seconds": overhead, "native_time_receipts": time_receipts, "pts_index_seconds_sum": sum(v.get("pts_index_seconds", 0) for v in time_receipts.values()), "pts_index_cost_scope": "P1 NativeTime decodes the whole source video once at first process_frame when official runner supplies no PTS. Included in official solution_sec; not solely 80ms rule computation.", "peak_resource_usage": "unknown_not_measured", "official_run_exit": code, "speed_caveat": "Diagnostic logging included; not clean benchmark. Do not subtract cold/warm prepare differences as P1 overhead.", "runtime_source_modified": False}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
