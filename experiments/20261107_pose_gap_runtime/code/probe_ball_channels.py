"""One diagnostic native121 pass; unchanged official forward, three heat channels.

Called by the existing server batch after its ordinary resource/environment
checks. This entrypoint does not contain SSH, model training or event scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def line(stream, value):
    stream.write(json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def status(point):
    return "none" if point is None else "low_confidence" if point["conf"] < .75 else "reliable"


def dist(a, b):
    return math.hypot(a["x"] - b["x"], a["y"] - b["y"])


def run(args):
    import numpy as np
    import av
    plan = read(args.plan)
    if plan["schema"] != "native121_ball_channels_probe_v001":
        raise ValueError("Unexpected probe plan")
    data_root = args.plan.resolve().parent
    for item in plan["local_inputs"].values():
        if sha(data_root / item["path"]) != item["sha256"]:
            raise ValueError("Probe data input hash differs: " + item["path"])
    videos = read(data_root / plan["local_inputs"]["videos"]["path"])["clips"]
    history_path = data_root / plan["local_inputs"]["historical_observations"]["path"]
    if len(videos) != 121 or sum(v["frame_count"] for v in videos) != 19778:
        raise ValueError("Wrong development-only scope")
    for rel, expected in plan["official_runtime_sha256"].items():
        if sha(args.project / rel) != expected:
            raise ValueError("Official runtime file differs: " + rel)
    for rel, expected in plan["probe_runtime_sha256"].items():
        if sha(args.project / rel) != expected:
            raise ValueError("Probe runtime file differs: " + rel)
    for asset in ("engine", "onnx"):
        if sha(Path(plan[asset]["server_path"])) != plan[asset]["sha256"]:
            raise ValueError("External model identity differs: " + asset)
    sys.path.insert(0, str(args.project.resolve()))
    from participant.ball_detector import BallDetector
    from participant.ball_components_v001.decoder import decode
    from participant.ball_channel_probe_v001.stream import ChannelAccumulator
    from core.trt import TrtModel
    import cv2
    import torch
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tick = time.perf_counter()
    model = TrtModel(plan["engine"]["server_path"])
    capture = {}
    def infer(value):
        result = model.infer(value)
        capture["heat"] = result
        return result
    detector = BallDetector(infer, plan["onnx"]["server_path"])
    detector.detect(np.zeros((288, 512, 3), np.uint8), 512, 288)
    prepare_seconds = time.perf_counter() - tick
    write(args.output / "execution_plan.json", dict(plan_sha256=sha(args.plan), argv=sys.argv,
        official_model_loading="core.trt.TrtModel existing engine; no builder invoked",
        diagnostic_only=True, labels_read=False, warmup_model_calls=1,
        preparation_seconds=prepare_seconds, engine=plan["engine"], onnx=plan["onnx"]))

    per_video = []
    all_tick = time.perf_counter()
    # Historical observations are compact per-video rows, streamed in video order.
    with history_path.open("r", encoding="utf-8") as historical, \
            (args.output / "window_channels.jsonl").open("x", encoding="utf-8") as window_out, \
            (args.output / "native_frame_channels.jsonl").open("x", encoding="utf-8") as native_out:
        for video in videos:
            vid = video["clip_id"]
            old = json.loads(next(historical))
            if old["video_id"] != vid:
                raise ValueError("Historical observations are not in fixed video order")
            old_points = old["detections_by_native_frame"]
            path = Path(plan["input_root"]) / video["path"]
            if sha(path) != video["media_sha256"]:
                raise ValueError("Native media hash differs: " + vid)
            pts = video["pts_seconds"]
            detector.reset()
            accumulator = ChannelAccumulator(video["width"], video["height"], pts, decode)
            channel_counts = {str(c): Counter() for c in range(3)}
            mean_counts, relation, sample_counts = Counter(), Counter(), Counter()
            differences, historical_differences = [], []
            seconds = Counter()
            ch1_exact = 0
            output_count = 0
            video_tick = time.perf_counter()

            def emit_native(item):
                nonlocal output_count
                output_count += 1
                mean_counts[status(item["all_pixel"])] += 1
                mean_counts["multi_component"] += len(item["components"]) > 1
                sample_counts[str(item["averaging_count"])] += 1
                if item["maximum_center_disagreement_px"] is not None:
                    differences.append(item["maximum_center_disagreement_px"])
                relation["detection_presence_disagreement"] += item["detection_presence_disagreement"]
                center = next((s for s in item["samples"] if s["channel"] == 1), None)
                if center is None:
                    relation["no_ch1_available_tail"] += 1
                else:
                    relation["ch1_" + status(center["all_pixel"]) + "__mean_" + status(item["all_pixel"])] += 1
                line(native_out, dict(video_id=vid, **item))

            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                iterator = iter(container.decode(stream))
                count = 0
                while True:
                    before = time.perf_counter()
                    try:
                        frame = next(iterator)
                    except StopIteration:
                        break
                    if count >= len(pts) or frame.pts is None or frame.time_base is None:
                        raise ValueError("Unexpected native frame count or unavailable PTS")
                    native_time = float(frame.pts * frame.time_base)
                    if abs(native_time - pts[count]) > 1e-8 or (frame.width, frame.height) != (video["width"], video["height"]):
                        raise ValueError("Native PTS or dimensions differ: " + vid)
                    rgb = frame.to_ndarray(format="rgb24")
                    seconds["decode_rgb"] += time.perf_counter() - before
                    before = time.perf_counter()
                    official = detector.detect(rgb, video["width"], video["height"])
                    seconds["official_preprocess_forward_ch1"] += time.perf_counter() - before
                    before = time.perf_counter()
                    window, completed = accumulator.push(capture["heat"], count)
                    reconstructed = window["channels"][1]["all_pixel"]
                    if (official is None) != (reconstructed is None) or (official is not None and
                            any(official[k] != reconstructed[k] for k in ("x", "y", "conf"))):
                        raise ValueError("Captured ch1 decoder does not equal official output")
                    ch1_exact += 1
                    for c in window["channels"]:
                        counts = channel_counts[str(c["channel"])]
                        if c["is_padding"]:
                            counts["padding_excluded"] += 1
                            continue
                        counts[status(c["all_pixel"])] += 1
                        counts["multi_component"] += len(c["components"]) > 1
                    if count > 0:
                        previous = old_points[count - 1]
                        relation["historical_" + status(previous) + "__newch1_" + status(official)] += 1
                        if previous is not None and official is not None:
                            historical_differences.append(dist(previous, official))
                    line(window_out, dict(video_id=vid, **window))
                    for item in completed:
                        emit_native(item)
                    seconds["channel_diagnostic_and_write"] += time.perf_counter() - before
                    count += 1
                if count != video["frame_count"]:
                    raise ValueError("Decoded frame count differs")
            before = time.perf_counter()
            for item in accumulator.finish():
                emit_native(item)
            seconds["channel_diagnostic_and_write"] += time.perf_counter() - before
            if output_count != count or accumulator.peak_pending_frames > 3:
                raise ValueError("Incorrect aggregation lifecycle")
            def distribution(values):
                return dict(count=len(values), median=float(np.median(values)),
                    p90=float(np.percentile(values, 90)), maximum=float(max(values))) if values else dict(count=0)
            report = dict(video_id=vid, frames=count, pts_verified=True, media_sha256=video["media_sha256"],
                actual_model_calls=count, ch1_exact_with_official=ch1_exact,
                channels={k:dict(v) for k,v in channel_counts.items()}, mean=dict(mean_counts),
                comparison_counts=dict(relation), averaging_counts=dict(sample_counts),
                center_disagreement_px=distribution(differences),
                old_vs_new_ch1_distance_px=distribution(historical_differences),
                peak_pending_heatmap_targets=accumulator.peak_pending_frames,
                seconds=dict(seconds), video_wall_seconds=time.perf_counter() - video_tick)
            per_video.append(report)
            print(json.dumps(dict(video_id=vid, completed_videos=len(per_video), frames=count,
                ch1_exact=ch1_exact, mean=report["mean"]), ensure_ascii=False), flush=True)
        if historical.read().strip():
            raise ValueError("Extra historical video records")
    summary = dict(schema="native121_ball_channels_result_v001", videos=len(per_video),
        frames=sum(v["frames"] for v in per_video), model_calls=sum(v["frames"] for v in per_video),
        warmup_calls=1, prepare_seconds=prepare_seconds, diagnostic_wall_seconds=time.perf_counter() - all_tick,
        peak_pending_heatmap_targets=max(v["peak_pending_heatmap_targets"] for v in per_video),
        frame_count_equal_all=True, pts_match_all=True, per_video=per_video,
        official_fps=None, heatmap_files_saved=0, labels_read=False, event_predictions_written=False,
        limitations=["Averaged heatmap is one fixed diagnostic hypothesis, not a validated improved detector.",
            "New ch1 is compared to historical points; cross-run drift is measured, not assumed zero.",
            "None/reliable counts and disagreement are not ball accuracy or contact F1.",
            "Diagnostic connected-components, serialization and CPU decode costs are not clean inference speed.",
            "The original network still consumes adjacent frames across native temporal gaps; gaps are recorded, not silently repaired."])
    summary["outputs_sha256"] = {name:sha(args.output/name) for name in ("window_channels.jsonl", "native_frame_channels.jsonl")}
    write(args.output / "summary.json", summary)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--plan", type=Path, required=True)
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    try:
        run(args)
    except Exception:
        write(args.output / "run_status.json", dict(status="failed", exit_code=1,
            started_at=started, finished_at=datetime.now(timezone.utc).isoformat(), traceback=traceback.format_exc()))
        (args.output / "exit_code.txt").write_text("1\n", encoding="utf-8")
        raise
    write(args.output / "run_status.json", dict(status="completed", exit_code=0,
        started_at=started, finished_at=datetime.now(timezone.utc).isoformat()))
    (args.output / "exit_code.txt").write_text("0\n", encoding="utf-8")


if __name__ == "__main__":
    main()
