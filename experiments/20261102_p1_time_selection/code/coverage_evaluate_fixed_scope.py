"""Evaluate declared fixed development scopes using the unchanged sealed evaluator.

Accept official predictions.jsonl (video_id/frame_id) or native event JSON lists.
No threshold search, inferred labels, frame shift, coordinate score, or FPS claim.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re


EVALUATOR_SHA = "051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3"
TIMELINE_HASHES = {
    "native15": "19bf18ffffbd199294f3e70d88a0b0991f6ce8de371eb3471ca3e696fee9349b",
    "preselected19_intersection4": "d359d75d7b3fbe7f648d863152a9fc9b8a46bdc9c9c5317f286120476bd62317",
}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def write(p, data):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def check(value, message):
    if not value:
        raise ValueError(message)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--mapped-assets", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--output", required=True, type=Path)
    a = ap.parse_args()
    check(not a.output.exists(), "Use a new output directory")
    dp = a.workspace / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(read(dp)["video_ids"])
    check(sha(dp) == "9cfc47ae2259a09e45fe62d9891cbbeafdbad6d6fca5eb9d58d8c54b28b32a5f", "Development allowlist changed")
    ep = a.mapped_assets / "sealed_source/evaluation/evaluate_timeline.py"
    check(sha(ep) == EVALUATOR_SHA, "Sealed evaluator changed")
    spec = importlib.util.spec_from_file_location("sealed_temporal", ep)
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    # Source predictions must come from the declared 121-only batch, never mixed
    # historical held-out results. Reject unknown/protected IDs before using rows.
    text = a.predictions.read_text(encoding="utf-8-sig")
    # Read only the ID field text before JSON-decoding event payloads. A mixed
    # historical file containing any undeclared ID is rejected in its entirety.
    declared_ids = re.findall(r'"(?:video_id|clip_id)"\s*:\s*"([^"]+)"', text)
    check(bool(declared_ids), "No explicit development video IDs")
    check(set(declared_ids) <= allowed, "Undeclared video ID: refused before decoding prediction payloads")
    rows = json.loads(text) if text.lstrip().startswith("[") else [json.loads(line) for line in text.splitlines() if line.strip()]
    check(isinstance(rows, list), "Expected JSON event list or JSONL event rows")
    for r in rows:
        cid = r.get("video_id", r.get("clip_id"))
        check(cid in allowed, "Prediction outside allowed development121")
        if "video_id" in r and "clip_id" in r:
            check(r["video_id"] == r["clip_id"], "Contradictory video aliases")
    summaries = {}
    for scope, expected in TIMELINE_HASHES.items():
        timeline_path = a.mapped_assets / ("timeline_" + scope + "_original_ids.json")
        check(sha(timeline_path) == expected, "Fixed timeline changed: " + scope)
        timeline = read(timeline_path)
        clips = evaluator.validate_timeline(timeline)
        native = []
        for r in rows:
            cid = r.get("video_id", r.get("clip_id"))
            if cid not in clips:
                continue
            f = r.get("native_frame_id", r.get("frame_id"))
            check(isinstance(f, int) and not isinstance(f, bool) and 0 <= f < clips[cid]["frame_count"], "Invalid native output frame")
            if "frame_id" in r:
                check(r["frame_id"] == f, "Contradictory frame aliases")
            pts = clips[cid]["pts_seconds"][f]
            if "pts_seconds" in r:
                check(abs(r["pts_seconds"] - pts) <= evaluator.EPS, "Provided native PTS disagrees with frame")
            # Original output frame_id is final display frame; no -1/lag correction.
            native.append({"clip_id": cid, "native_frame_id": f, "pts_seconds": pts})
        write(a.output / scope / "native_predictions.json", native)
        summaries[scope] = {}
        for name, tolerance in [("strict", 0.0), ("tolerance40ms", .040)]:
            result = evaluator.evaluate(timeline, native, tolerance)
            write(a.output / scope / (name + ".json"), result)
            summaries[scope][name] = {
                "metrics_on_declared_evaluable_regions": result["metrics_on_evaluable_regions"],
                "unknown_excluded_predictions": result["unknown_excluded_predictions"],
                "partial_positive_excluded_predictions": result["partial_positive_excluded_predictions"],
                "total_predictions_in_scope": result["total_predictions"],
                "eligible_positive_events": result["eligible_positive_events"],
                "coverage": result["coverage"]["total"],
            }
    receipt = {
        "status": "passed", "arm": a.arm, "prediction_source_path": str(a.predictions),
        "prediction_source_sha256": sha(a.predictions), "source_prediction_rows": len(rows),
        "mapped_assets": str(a.mapped_assets), "timeline_hashes": TIMELINE_HASHES,
        "evaluator_sha256": EVALUATOR_SHA, "adapter_sha256": sha(__file__),
        "frame_mapping": "Zero-based native output display frame; identity mapping; no shift, no FPS conversion.",
        "primary": "strict", "diagnostic_only": "fixed40ms", "annotation_changes": 0,
        "independent_generalization": False, "full121_f1": None, "official_score": None,
        "limitations": "Exposed provisional development timeline only; unknown remains excluded. No model forward or end-to-end speed measurement.",
        "summary": summaries,
        "output_hashes": {p.relative_to(a.output).as_posix(): sha(p) for p in sorted(a.output.rglob("*")) if p.is_file()},
    }
    write(a.output / "receipt.json", receipt)
    print(json.dumps({"arm": a.arm, "summary": summaries}, ensure_ascii=False))


if __name__ == "__main__":
    main()
