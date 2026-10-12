"""One detector pass, two decoders: causal E01b audit, not an FPS benchmark."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "participant/pingpang"))

import numpy as np
from core.dataset import load_manifest
from core.decoder import decode_video
from core.trt import TrtModel
from participant.ball_detector_e01 import BallDetectorE01 as BallDetector
from participant.ball_detector_e01 import extract_candidates
from participant.ball_detector_e01b import decode_peak_window
from participant.solution import Solution


class RecordedDetection:
    point = None

    def reset(self):
        self.point = None

    def detect(self, _frame, _w, _h):
        return self.point


def save_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def score_predictions(predictions, metas, gt_path, scorer):
    metadata = {v.video_id: {"width": v.width, "height": v.height, "n_frames": v.n_frames} for v in metas}
    gt = scorer.load_events(gt_path, metadata, ground_truth=True)
    pred = scorer.load_events(predictions, metadata)
    per_video = {v.video_id: scorer.score_events(pred[v.video_id], gt[v.video_id]) for v in metas}
    per_angle = {}
    for angle in ["0度", "45度", "90度"]:
        rows = [per_video[v.video_id] for v in metas if v.angle == angle]
        counts = {k: sum(row[k] for row in rows) for k in ["tp", "fp", "fn"]}
        per_angle[angle] = scorer.prf(**counts)
    counts = {k: sum(row[k] for row in per_video.values()) for k in ["tp", "fp", "fn"]}
    return {"aggregate": scorer.prf(**counts), "per_angle": per_angle,
            "accuracy_out_of_75": 25 * sum(row["f1"] for row in per_angle.values()),
            "per_video": per_video, "inference_fps": None, "total_out_of_100": None}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    args = parser.parse_args()
    output = args.experiment / "runs/same_heat_audit"
    output.mkdir(exist_ok=False)
    cache = args.experiment / "cache/representative_heatmaps"
    cache.mkdir()
    manifest_path = ROOT / "participant/pingpang/public_data/manifest.json"
    metas = load_manifest(manifest_path)
    model = TrtModel(args.engine)
    heat_holder = {}

    def infer(inp):
        result = model.infer(inp)
        heat_holder["heat"] = result[0, 1]
        return result

    detector = BallDetector(infer, ROOT / "participant/pingpang/participant/weights/ball.onnx")
    selections = {}
    for angle in ["0度", "45度", "90度"]:
        first = next(v for v in metas if v.angle == angle)
        selections[first.video_id] = {15, 30, min(60, first.n_frames - 2)}
    selections.setdefault("v000085", set()).update([77, 78, 149, 150])
    selections.setdefault("v000095", set()).update([1, 2])
    stats = []
    snapshots = []
    start = time.monotonic()
    paths = {name: output / f"{name}_predictions.jsonl" for name in ["baseline", "candidate"]}
    with paths["baseline"].open("x", encoding="utf-8") as base_stream, paths["candidate"].open("x", encoding="utf-8") as candidate_stream, (output / "decoder_track.jsonl").open("x", encoding="utf-8") as tracks:
        for meta in metas:
            detector.reset()
            solutions = [Solution(), Solution()]
            for solution in solutions:
                solution.det = RecordedDetection()
                solution.reset(meta)
            frames = multi = changed = observed_multi = 0
            max_distance = 0.0
            for fid, frame in decode_video(meta, ROOT / "participant/pingpang/public_data", "gpu"):
                original = detector.detect(frame, meta.width, meta.height)
                heat = heat_holder["heat"]
                candidates = extract_candidates(heat, meta.width, meta.height)
                point = decode_peak_window(heat, meta.width, meta.height)
                selected = {"x": point.x, "y": point.y, "conf": point.conf} if point else None
                if original is not None:
                    assert selected is not None and original["conf"] == selected["conf"]
                    distance = math.hypot(original["x"] - selected["x"], original["y"] - selected["y"])
                    max_distance = max(max_distance, distance)
                    changed += distance > 1e-8
                multi += len(candidates) > 1
                observed_multi += fid > 0 and len(candidates) > 1
                tracks.write(json.dumps({"video_id": meta.video_id, "processing_frame_id": fid,
                    "observation_frame_id": fid - 1, "baseline": original, "candidate": selected,
                    "regions": [vars(c) for c in candidates]}, ensure_ascii=False) + "\n")
                observation = fid - 1
                if observation in selections.get(meta.video_id, set()):
                    target = cache / f"{meta.video_id}_{observation:06d}.npz"
                    np.savez_compressed(target, heat=heat, processing_frame_id=fid, observation_frame_id=observation,
                                        original_width=meta.width, original_height=meta.height)
                    snapshots.append({"path": str(target.relative_to(ROOT)),
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                        "region_count": len(candidates), "baseline": original, "candidate": selected})
                frame_meta = {"frame_id": fid, "width": meta.width, "height": meta.height}
                for solution, detection, stream in zip(solutions, [original, selected], [base_stream, candidate_stream]):
                    solution.det.point = detection
                    for event in solution.process_frame(None, frame_meta):
                        stream.write(json.dumps({"video_id": meta.video_id, "frame_id": event.frame_id,
                                                 "x": event.x, "y": event.y}) + "\n")
                frames += 1
            assert frames == meta.n_frames
            for solution, stream in zip(solutions, [base_stream, candidate_stream]):
                for event in solution.finish_video(meta):
                    stream.write(json.dumps({"video_id": meta.video_id, "frame_id": event.frame_id,
                                             "x": event.x, "y": event.y}) + "\n")
            stats.append({"video_id": meta.video_id, "frames": frames,
                          "multi_region_processing_frames": multi, "multi_region_real_observations": observed_multi,
                          "changed_center_processing_frames": changed, "max_center_distance_px": max_distance})
            print(json.dumps(stats[-1]), flush=True)
    source = ROOT / "experiments/blurball_20260929/code/scoring/score.py"
    assert hashlib.sha256(source.read_bytes()).hexdigest() == "2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5"
    spec = importlib.util.spec_from_file_location("frozen_scorer", source)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    scores = {name: score_predictions(path, metas, ROOT / "participant/pingpang/public_data/gt_public.jsonl", scorer)
              for name, path in paths.items()}
    save_json(output / "summary.json", {"status": "complete", "kind": "one_real_detector_pass_two_decoders",
        "frames": sum(row["frames"] for row in stats), "by_video": stats, "representative_heatmaps": snapshots,
        "baseline_and_candidate_share_identical_heatmaps": True, "scores": scores,
        "wall_seconds": time.monotonic() - start, "inference_fps": None, "performance_points": None,
        "caveat": "E01 fixed region vs 5x5 same-region center. Public development diagnostic; audit overhead is not benchmark FPS; original official event rules reused."})
    print("SAME_HEAT_AUDIT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
