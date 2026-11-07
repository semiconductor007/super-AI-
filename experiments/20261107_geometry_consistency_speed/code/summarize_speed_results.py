"""Summarize the four completed runs; never loads GT, models, or remote services."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.collection / "extracted/runs/table_speed_v001"
    batch = read(root / "batch_receipt.json")
    assert batch["completed"] and batch["exit_code"] == 0
    assert batch["model_runs_started"] == 4
    report = dict(collection=str(args.collection.resolve().relative_to(EXP)),
                  started_at_utc=batch["started_at_utc"], finished_at_utc=batch["finished_at_utc"],
                  model_runs_started=4, training_runs=0, scoring_runs=0, scopes={},
                  limitations=["One fixed-order pair per scope; not stable speed estimates",
                               "Timing categories overlap and must not be added into total cost",
                               "Official timing/FPS are rounded; 50.0 is not evidence of headroom",
                               "No accuracy evaluation; only final and internal output comparison"])
    for scope in ("public15", "fixed10_cpu"):
        comparison = read(root / scope / "equivalence_comparison.json")
        result = {key: comparison[key] for key in (
            "exact_semantic_equivalence", "final_frame_xy_exact", "complete_two_d_events_exact",
            "model_call_counts_exact", "thresholds_relaxed")}
        result["arms"] = {}
        for arm, mode in (("STREAMING_3D", "streaming_3d"), ("TABLE_FAST", "table_fast")):
            folder = root / scope / arm
            receipt = read(folder / "arm_receipt.json")
            assert receipt["completed"] and receipt["exit_code"] == 0
            counts, costs, per_video = defaultdict(int), defaultdict(float), {}
            for path in sorted((folder / mode).glob("*.json")):
                if path.name.endswith("_evidence.json"):
                    continue
                video = read(path)
                for key, value in video["public_models"]["counts"].items():
                    counts[key] += value
                for key, value in video["public_models"]["timing_seconds"].items():
                    costs[key] += value
                for key, value in video["spatial_timing_seconds"].items():
                    costs["spatial/" + key] += value
                for key in ("event_decision_seconds", "spatial_finish_seconds", "fusion_seconds", "video_wall_seconds"):
                    costs[key] += video[key]
                per_video[path.stem] = dict(video_wall_seconds=video["video_wall_seconds"],
                    table_calls=video["public_models"]["counts"]["table_model_completed"])
            result["arms"][arm] = {key: receipt[key] for key in (
                "timing", "performance", "process_wall_seconds", "resource_observed_peaks", "decision_validation")}
            result["arms"][arm].update(costs=dict(costs), counts=dict(counts), per_video=per_video,
                predictions_sha256=hashlib.sha256((folder / "predictions.jsonl").read_bytes()).hexdigest())
        original, fast = (result["arms"][key] for key in ("STREAMING_3D", "TABLE_FAST"))
        result["infer_seconds_change"] = fast["timing"]["infer_sec"] - original["timing"]["infer_sec"]
        result["infer_seconds_reduction_percent"] = -100 * result["infer_seconds_change"] / original["timing"]["infer_sec"]
        result["cost_changes_seconds"] = {key: fast["costs"][key] - value for key, value in original["costs"].items()}
        result["per_video_wall_changes_seconds"] = {key: fast["per_video"][key]["video_wall_seconds"] - value["video_wall_seconds"]
                                                    for key, value in original["per_video"].items()}
        report["scopes"][scope] = result
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for scope, result in report["scopes"].items():
        print(scope, "infer reduction %", round(result["infer_seconds_reduction_percent"], 4),
              "final exact", result["final_frame_xy_exact"],
              "internal exact", result["exact_semantic_equivalence"])


if __name__ == "__main__":
    main()
