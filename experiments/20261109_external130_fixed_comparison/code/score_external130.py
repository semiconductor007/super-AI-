#!/usr/bin/env python3
"""Score one complete frozen external130 run using the unmodified v006 engine.

Standard library only. Importing this adapter does not load labels or predictions.
The CLI refuses incomplete inference, preserves input bytes, and creates a new
result directory. No model inference, training, or tolerance tuning occurs here.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
ARMS = ("OFFICIAL", "STATIC_FINAL", "MASKED_TABLE", "CHANNEL_TABLE", "STREAM3D_TABLE_FAST")
EXPECTED_ARCHIVE = "5a2c046668d62bfc8558cada3ff004d88564d97f230bdb0d5b56eadf1de64d98"
EXPECTED_TOP = {
    "VERSION.json": "16f14d8bc1cf91f94e008cb7774970ef7c9273a5296d3e36713cb7bcd4538677",
    "manifest.json": "0f3e535cac268f14c52202fd9201aed7240b0c10e7d2fe2053184ce2ef74fade",
    "selection_policy.json": "6ddb64eeccfe54ec16d4075bb95028132aa59d3441d87f5a08f359bee4bf9f24",
}
COUNT_KEYS = ("predictions", "scored_events", "ignored_predictions", "excluded_special_events",
              "excluded_without_coordinate_events", "unknown_ranges", "excluded_unresolved_type_events",
              "ignored_unresolved_type_predictions")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decode_json(text):
    return json.loads(text, parse_constant=lambda value: (_ for _ in ()).throw(
        ValueError("Non-finite JSON constant: " + value)))


def read_json(path):
    return decode_json(Path(path).read_text(encoding="utf-8-sig"))


def write_new(path, data):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def verified_package():
    """Check all extracted source bytes before importing the delivered code."""
    root, receipt_path = HERE / "runs/labels_v006", HERE / "analysis/labels_v006_receipt.json"
    receipt = read_json(receipt_path)
    require(receipt.get("schema") == "external130_label_extraction.v1", "Unknown extraction receipt")
    require(receipt.get("archive_sha256") == EXPECTED_ARCHIVE, "Unexpected source archive")
    records = receipt.get("files")
    require(isinstance(records, dict) and len(records) == receipt.get("file_count") == 141,
            "Incomplete extracted-file receipt")
    for relative, record in records.items():
        path = (root / relative).resolve()
        require(path.is_relative_to(root.resolve()), "Receipt path escapes frozen labels")
        require(path.is_file() and sha(path) == record["sha256"] and path.stat().st_size == record["bytes"],
                "Frozen extracted input changed: " + relative)
    for relative, expected in EXPECTED_TOP.items():
        require(records[relative]["sha256"] == expected, "Frozen top-level identity changed: " + relative)
    engine = load_module("engine_v1", root / "evaluation_tools/engine_v1.py")
    wrapper = load_module("external130_delivered_wrapper", root / "evaluation_tools/evaluate_package.py")
    package = wrapper.load_package(root)
    videos = package["manifest"]["videos"]
    require(len(videos) == 130 and sum(v["n_frames"] for v in videos) == 16126, "Expected 130 videos / 16126 frames")
    require(len({v["source"]["source_group"] for v in videos}) == 48, "Source-group identities changed")
    origins = label_origins(package)
    require(Counter(origins.values()) == {"original_AI_reference": 755, "local_human_addition": 104},
            "AI / human event provenance changed")
    return package, wrapper, engine, receipt


def label_origins(package):
    return {(vid, event["event_id"]):
            "local_human_addition" if isinstance(event.get("human_review"), dict) else "original_AI_reference"
            for vid, annotation in package["annotations"].items() for event in annotation["events"]}


def read_predictions(path):
    """Adapt official zero-based JSONL without changing frames, XY, or duplicates."""
    predictions = []
    with Path(path).open("r", encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = decode_json(line)
            require(isinstance(row, dict), f"Prediction line {line_number}: expected object")
            require(all(key in row for key in ("video_id", "frame_id", "x", "y")),
                    f"Prediction line {line_number}: missing official event fields")
            predictions.append({"prediction_id": row.get("prediction_id", f"L{line_number:08d}"),
                                "video_id": row["video_id"], "frame_id": row["frame_id"],
                                "x": row["x"], "y": row["y"], "source_line": line_number})
    return predictions


def check_complete_run(status, predictions, manifest, exit_code):
    """Independent run completion checks; never interpret a failed run as low F1."""
    require(integer(exit_code) and exit_code == 0, "Inference process did not exit successfully")
    require(status.get("status") == "ok", "run_status is not ok")
    require(isinstance(status.get("finished_at"), str) and status["finished_at"], "Missing completion timestamp")
    videos = {v["video_id"]: v for v in manifest["videos"]}
    require(len(videos) == 130 and sum(v["n_frames"] for v in videos.values()) == 16126,
            "Completion check requires the frozen external130 manifest")
    rows = status.get("videos")
    require(isinstance(rows, list) and len(rows) == 130 and all(isinstance(row, dict) for row in rows),
            "Missing per-video completion records")
    ids = [row.get("video_id") for row in rows]
    require(len(set(ids)) == len(ids) and set(ids) == set(videos), "Run video identities differ from all130")
    counts = Counter(p["video_id"] for p in predictions)
    require(set(counts) <= set(videos), "Predictions include out-of-scope video IDs")
    for row in rows:
        vid = row["video_id"]
        require(row.get("status") == "ok", "Video did not complete: " + vid)
        require(integer(row.get("frames")) and row["frames"] == videos[vid]["n_frames"],
                "Incomplete decoded frame count: " + vid)
        require(integer(row.get("predictions")) and row["predictions"] == counts[vid],
                "Prediction file / per-video count mismatch: " + vid)
    totals = status.get("totals", {})
    expected = {"videos": 130, "ok": 130, "failed": 0, "skipped": 0,
                "frames": 16126, "predictions": len(predictions)}
    for key, value in expected.items():
        require(integer(totals.get(key)) and totals[key] == value, "Incomplete or inconsistent run totals: " + key)
    validation = status.get("validation", {})
    require(integer(validation.get("n_errors")) and validation["n_errors"] == 0
            and validation.get("errors") == [], "Official output validation failed or missing")
    require(integer(validation.get("n_lines")) and validation["n_lines"] == len(predictions),
            "Official validation / prediction count mismatch")
    if "performance" in status:
        require(status["performance"].get("total_frames") == 16126, "Performance frame count mismatch")
    return {"complete": True, "exit_code": 0, **expected,
            "zero_prediction_videos": sorted(set(videos) - set(counts)),
            "timing": status.get("timing"), "performance": status.get("performance"),
            "validation_warnings": validation.get("n_warnings"),
            "note": "Zero events are valid only when a complete per-video record independently confirms zero output."}


def metric(tp, fp, fn):
    return {"TP": tp, "FP": fp, "FN": fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "F1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None}


def summarize(rows):
    result = metric(*(sum(row[key] for row in rows) for key in ("TP", "FP", "FN")))
    result.update({key: sum(row.get(key, 0) for row in rows) for key in COUNT_KEYS})
    return result


def add_breakdowns(variant, video_ids, package):
    chosen = set(video_ids)
    videos = {v["video_id"]: v for v in package["manifest"]["videos"]}
    per_video = [row for row in variant["per_video"] if row["video_id"] in chosen]
    by_group = {}
    for row in per_video:
        group = videos[row["video_id"]]["source"]["source_group"]
        by_group.setdefault(group, []).append(row)
    group_rows = [{"source_group": name, "video_ids": [r["video_id"] for r in rows],
                   "videos": len(rows), **summarize(rows)} for name, rows in sorted(by_group.items())]
    macro = {"source_groups": len(group_rows), "definition": "Unweighted mean of defined per-source-group metrics"}
    for key in ("precision", "recall", "F1"):
        values = [row[key] for row in group_rows if row[key] is not None]
        macro[key] = sum(values) / len(values) if values else None
        macro[key + "_defined_groups"] = len(values)
    origins, provenance = label_origins(package), {}
    for name in ("original_AI_reference", "local_human_addition"):
        rows = [row for row in variant["event_details"]
                if row["video_id"] in chosen and origins[(row["video_id"], row["event_id"])] == name]
        tp, fn = (sum(row["status"] == status for row in rows) for status in ("TP", "FN"))
        provenance[name] = {"annotated_events": len(rows), "scorable_events": tp + fn,
                            "TP": tp, "FN": fn, "recall": tp / (tp + fn) if tp + fn else None,
                            "excluded_status_counts": dict(Counter(row["status"] for row in rows
                                                                     if row["status"] not in ("TP", "FN")))}
    return {"video_ids": list(video_ids), "videos": len(video_ids), "micro": summarize(per_video),
            "source_group_macro": macro, "per_source_group": group_rows, "per_video": per_video,
            "GT_provenance_recall_only": provenance,
            "provenance_note": "FP, precision, and F1 are not split by GT origin; unmatched predictions have no GT origin."}


def evaluate_frozen(package, wrapper, predictions):
    """Two type policies, unchanged five variants; subsets reuse identical outputs."""
    all_ids = package["selection"]["scopes"]["all130_diagnostic"]["video_ids"]
    camera_ids = package["selection"]["scopes"]["camera_screened89_provisional"]["video_ids"]
    camera_set = set(camera_ids)
    scopes = {"all130_diagnostic": all_ids, "camera_screened89_provisional": camera_ids,
              "camera_issue41_diagnostic": [vid for vid in all_ids if vid not in camera_set]}
    outputs, comparison = {}, {}
    for policy in ("safe", "as_recorded"):
        result = wrapper.evaluate_loaded(package, predictions, "all130_diagnostic", policy)
        outputs[policy] = result
        comparison[policy] = {scope: {name: add_breakdowns(variant, ids, package)
                                     for name, variant in result["variants"].items()}
                              for scope, ids in scopes.items()}
    return outputs, comparison


def score_arm(arm, arm_dir, exit_code_file, output_dir):
    require(arm in ARMS, "Not one of the five frozen version names")
    arm_dir, exit_code_file, output_dir = map(lambda p: Path(p).resolve(), (arm_dir, exit_code_file, output_dir))
    require(not output_dir.exists(), "Output directory already exists; preserve previous results")
    require(not output_dir.is_relative_to((HERE / "runs/labels_v006").resolve()), "Do not write into frozen labels")
    paths = {"predictions": arm_dir / "predictions.jsonl", "run_status": arm_dir / "run_status.json",
             "exit_code": exit_code_file}
    require(all(path.is_file() for path in paths.values()), "Missing predictions, run_status, or process exit-code file")
    code_text = exit_code_file.read_text(encoding="utf-8-sig").strip()
    require(code_text == "0", "Inference process exit-code file must contain 0")
    package, wrapper, engine, receipt = verified_package()
    fingerprints = {name: sha(path) for name, path in paths.items()}
    status, predictions = read_json(paths["run_status"]), read_predictions(paths["predictions"])
    completion = check_complete_run(status, predictions, package["manifest"], 0)
    engine.validate_data(package["manifest"], package["annotations"], predictions)
    results, comparisons = evaluate_frozen(package, wrapper, predictions)
    require(fingerprints == {name: sha(path) for name, path in paths.items()}, "Run inputs changed during scoring")
    metadata = {"schema": "external130_fixed_arm_reference.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
                "arm": arm, "input_paths": {name: str(path) for name, path in paths.items()},
                "input_sha256": fingerprints, "adapter_sha256": sha(__file__),
                "labels_receipt_sha256": sha(HERE / "analysis/labels_v006_receipt.json"),
                "archive_sha256": receipt["archive_sha256"], "completion": completion,
                "protocol": receipt["evaluation_protocol"], "limits": receipt["limits"],
                "known_boundary_risk": receipt["known_boundary_risk"],
                "not_official_score": True, "independent_blind_test_proven": False,
                "model_inference_performed_by_scorer": False, "training": False,
                "time_mapping": "Official zero-based delivered-frame IDs retained exactly; no offset or resampling.",
                "subset_derivation": "All130 per-video event matches summed over frozen camera89 and complementary41; no predictions altered.",
                "arm_identity_limit": "Arm label identifies the requested run; source/weight/config freeze is recorded independently by the inference runner."}
    output_dir.mkdir(parents=True, exist_ok=False)
    write_new(output_dir / "input_seal.json", metadata)
    write_new(output_dir / "adapted_predictions.json", {"predictions": predictions, "adaptation": metadata["time_mapping"]})
    for policy, result in results.items():
        result["handoff_protocol"]["predictions_sha256"] = fingerprints["predictions"]
        result["fixed_run"] = {"arm": arm, "complete": True, "input_seal": "input_seal.json"}
        write_new(output_dir / f"all130_{policy}_details.json", result)
    write_new(output_dir / "comparison.json", {"metadata": metadata, "results": comparisons})
    written = {p.name: sha(p) for p in output_dir.iterdir() if p.is_file()}
    write_new(output_dir / "score_status.json", {"status": "ok", "arm": arm,
                                                "complete_inference_verified": True, "files_sha256": written})
    return {"arm": arm, "output": str(output_dir),
            "primary": comparisons["safe"]["all130_diagnostic"]["representative_time"]["micro"],
            "spatiotemporal_reference": comparisons["safe"]["all130_diagnostic"]["representative_spatiotemporal"]["micro"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--arm-dir", type=Path, required=True, help="Directory containing official predictions.jsonl and run_status.json")
    parser.add_argument("--exit-code-file", type=Path, required=True, help="Inference runner's file containing integer process exit code")
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory; existing output is never replaced")
    args = parser.parse_args()
    try:
        print(json.dumps(score_arm(args.arm, args.arm_dir, args.exit_code_file, args.output_dir), ensure_ascii=False))
    except (ValueError, KeyError, TypeError, OSError, AttributeError) as exc:
        parser.exit(2, "REFUSED: " + str(exc) + "\n")


if __name__ == "__main__":
    main()
