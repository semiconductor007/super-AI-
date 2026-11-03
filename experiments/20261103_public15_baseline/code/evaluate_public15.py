"""Evaluate two completed official-public15 runs using the byte-frozen scorer.

This wrapper adds identity/completion gates and receipt-derived process timing.
It does not alter matching, coordinates, frame tolerance, ignored-point policy,
or score formulas. No model, decoder, network, or training is invoked.
"""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREPARE = ROOT / "experiments/20261103_public15_baseline_prepare"
SCORER_PATH = Path(__file__).with_name("frozen_scorer.py")
SCORER_SHA = "2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5"
MANIFEST_SHA = "2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4"
GT_SHA = "f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98"
ENGINE_SHA = "ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a"
PUBLIC_FRAMES = {
    "v000001": 125, "v000010": 116, "v000019": 178,
    "v000028": 101, "v000037": 95, "v000038": 197,
    "v000047": 89, "v000057": 131, "v000066": 113,
    "v000075": 68, "v000085": 208, "v000094": 98,
    "v000095": 221, "v000106": 191, "v000117": 178,
}
TOTAL_FRAMES = 2109
ENTRYPOINTS = {
    "official": "participant.solution:Solution",
    "p1": "participant.p1_pts_parallel:Solution",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require_hash(path, expected, description):
    actual = sha(path)
    require(actual == expected, f"{description}: raw-byte SHA mismatch")
    return actual


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def finite(value, *, positive=False):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and (value > 0 if positive else value >= 0))


def integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def exact_count(value, expected, name):
    require(integer(value) and value == expected, f"{name}: expected integer {expected}")


def import_scorer():
    require_hash(SCORER_PATH, SCORER_SHA, "frozen scorer")
    spec = importlib.util.spec_from_file_location("public15_byte_frozen_scorer", SCORER_PATH)
    require(spec is not None and spec.loader is not None, "Cannot load frozen scorer")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_manifest(doc):
    require(isinstance(doc, dict) and isinstance(doc.get("videos"), list), "Invalid manifest shape")
    videos = doc["videos"]
    require(len(videos) == 15, "Manifest must contain fixed 15 public videos")
    ids = [row.get("video_id") for row in videos]
    require(len(set(ids)) == 15 and set(ids) == set(PUBLIC_FRAMES), "Public15 ID set mismatch")
    for row in videos:
        vid = row["video_id"]
        exact_count(row.get("n_frames"), PUBLIC_FRAMES[vid], f"{vid}.n_frames")
        exact_count(row.get("width"), 1920, f"{vid}.width")
        exact_count(row.get("height"), 1080, f"{vid}.height")
    require(sum(row["n_frames"] for row in videos) == TOTAL_FRAMES, "Public15 frame sum mismatch")
    require(Counter(row.get("angle") for row in videos) == {"0度": 5, "45度": 7, "90度": 3},
            "Public15 angle coverage mismatch")
    return {row["video_id"]: row for row in videos}


def check_status(status, by_id, predictions):
    require(isinstance(status, dict) and status.get("status") == "ok", "Run is not completed/ok")
    rows = status.get("videos")
    require(isinstance(rows, list) and len(rows) == 15, "run_status must contain 15 video records")
    ids = [row.get("video_id") for row in rows]
    require(len(set(ids)) == 15 and set(ids) == set(by_id), "run_status public15 IDs differ/duplicate")
    count = sum(len(events) for events in predictions.values())
    for row in rows:
        vid = row["video_id"]
        require(row.get("status") == "ok", f"{vid}: incomplete video")
        exact_count(row.get("frames"), by_id[vid]["n_frames"], f"{vid}.frames")
        exact_count(row.get("predictions"), len(predictions[vid]), f"{vid}.predictions")
        require(not row.get("cpu_fallback", False), f"{vid}: GPU protocol rejects CPU fallback")
    expected_totals = {"videos": 15, "ok": 15, "failed": 0, "skipped": 0,
                       "cpu_fallback": 0, "frames": TOTAL_FRAMES, "predictions": count}
    for key, expected in expected_totals.items():
        exact_count(status.get("totals", {}).get(key), expected, f"totals.{key}")
    validation = status.get("validation", {})
    exact_count(validation.get("n_errors"), 0, "validation.n_errors")
    exact_count(validation.get("n_lines"), count, "validation.n_lines")
    require(validation.get("errors") == [], "Validation errors are not empty")
    require(not status.get("output_size_exceeded"), "Output size check failed")
    timing = status.get("timing", {})
    for key in ("prepare_sec", "engine_build_sec", "infer_sec", "total_sec"):
        require(finite(timing.get(key), positive=key in ("infer_sec", "total_sec")),
                f"Missing/nonfinite/invalid timing.{key}")
    # Official framework rounds these fields to 0.1 s. These tolerances check
    # serialization consistency only; they are not scoring/algorithm thresholds.
    require(abs(timing["prepare_sec"] + timing["infer_sec"] - timing["total_sec"]) <= 0.151,
            "Rounded prepare + infer does not reconcile with framework total")
    require(timing["engine_build_sec"] <= timing["prepare_sec"] + 0.101,
            "Engine build is not contained within prepare")
    require(timing["engine_build_sec"] == 0, "This comparison requires the cached engine; engine build must be zero")
    require(status.get("solution_info", {}).get("backend") == "tensorrt_cached",
            "This comparison requires solution_info.backend=tensorrt_cached")
    perf = status.get("performance", {})
    exact_count(perf.get("total_frames"), TOTAL_FRAMES, "performance.total_frames")
    require(finite(perf.get("infer_fps"), positive=True), "Missing/invalid framework infer_fps")
    require(perf.get("infer_sec") == timing["infer_sec"], "Performance/infer timing mismatch")
    # FPS uses unrounded seconds, whereas saved infer_sec has 0.1 s precision.
    sec = timing["infer_sec"]
    lower = TOTAL_FRAMES / (sec + 0.0500001) - 0.0500001
    upper = TOTAL_FRAMES / (sec - 0.0500001) + 0.0500001 if sec > 0.0500001 else math.inf
    require(lower <= perf["infer_fps"] <= upper, "infer_fps incompatible with rounded infer_sec")
    return count


def check_receipt(receipt, arm, pred_sha, status_sha, status):
    require(receipt.get("schema") == "public15_arm_receipt.v1", "Unexpected runner receipt schema")
    require(receipt.get("completed") is True, "Runner receipt has not completed all postchecks")
    exact_count(receipt.get("exit_code"), 0, "runner exit_code")
    require(receipt.get("predictions_sha256") == pred_sha, "Receipt/predictions SHA mismatch")
    require(receipt.get("run_status_sha256") == status_sha, "Receipt/run_status SHA mismatch")
    require(receipt.get("input_manifest_sha256") == MANIFEST_SHA, "Receipt input manifest mismatch")
    require(receipt.get("entrypoint") == ENTRYPOINTS[arm], f"{arm}: unexpected entrypoint")
    require(receipt.get("decoder") == "gpu", "Expected explicit GPU decoder receipt")
    require(receipt.get("engine_sha256") == ENGINE_SHA, "Runner TRT engine identity mismatch")
    wall = receipt.get("process_wall_seconds")
    require(finite(wall, positive=True), "Missing/invalid runner process wall time")
    require(wall + 0.101 >= status["timing"]["total_sec"],
            "Process wall time is shorter than rounded framework total")
    peaks = receipt.get("resource_observed_peaks")
    require(isinstance(peaks, dict), "Missing runner resource-observation object")
    require(finite(peaks.get("sample_interval_seconds"), positive=True), "Invalid resource sampling interval")
    require(isinstance(peaks.get("scope"), str) and peaks["scope"], "Missing resource observation scope")
    for key in ("process_tree_rss_mb_peak", "device_memory_used_mb_peak", "device_gpu_utilization_percent_peak"):
        require(key in peaks and (peaks[key] is None or finite(peaks[key])), f"Invalid/missing {key}")
    return {
        "framework_infer_seconds": status["timing"]["infer_sec"],
        "framework_infer_fps": status["performance"]["infer_fps"],
        "framework_prepare_seconds": status["timing"]["prepare_sec"],
        "framework_engine_build_seconds_subset_of_prepare": status["timing"]["engine_build_sec"],
        "framework_total_seconds_including_prepare": status["timing"]["total_sec"],
        "framework_total_fps_including_prepare": TOTAL_FRAMES / status["timing"]["total_sec"],
        "runner_process_wall_seconds": wall,
        "runner_process_throughput_frames_per_second": TOTAL_FRAMES / wall,
        "runner_observed_resources": peaks,
        "scopes": {
            "infer": "Official framework inference loop: decode, solution, prediction writes and runner overhead; excludes prepare.",
            "framework_total": "Framework run() wall time includes prepare/engine build; excludes process startup and later run.py validation.",
            "process": "Measured by batch runner around this run.py subprocess only; includes startup and validation, excludes outer batch prechecks/packaging.",
            "resources": "Sampled observations copied from receipt; device GPU memory/utilization is device-wide, not exact per-process peak.",
            "not_measured_here": "No batch wall time, media preparation cost, model-only FPS or hidden-score timing is inferred.",
        },
    }


def error_summary(score):
    matches = [row for video in score["per_video"] for row in video["matches"]]
    frames = [row["frame_error"] for row in matches]
    xy = [row["position_error_px"] for row in matches]

    def stats(values):
        return {"count": len(values), "mean": statistics.fmean(values) if values else None,
                "median": statistics.median(values) if values else None,
                "max": max(values) if values else None}

    return {"matched_only": True, "absolute_frame_error": stats(frames),
            "frame_error_histogram": dict(sorted(Counter(frames).items())),
            "euclidean_xy_error_pixels": stats(xy),
            "scope": "Frozen matching pairs only; per-video matches retain original prediction/GT line numbers and both frame IDs. No milliseconds are inferred from 25 FPS."}


def evaluate(args):
    require(not args.output_dir.exists(), "Output directory already exists; refusing to overwrite")
    source_paths = {"wrapper": Path(__file__), "frozen_scorer": SCORER_PATH,
                    "manifest": args.manifest, "ground_truth": args.gt}
    for arm in ENTRYPOINTS:
        for kind, suffix in (("predictions", "predictions"), ("run_status", "run_status"), ("receipt", "receipt")):
            path = getattr(args, arm + "_" + suffix)
            require(path is not None, f"{arm}: predictions, run status and runner receipt are required")
            source_paths[f"{arm}_{kind}"] = path
    # Snapshot before validation, then recheck after scoring so a change between
    # completion/receipt checks and frozen evaluation cannot become accepted.
    hashes_before = {key: sha(path) for key, path in source_paths.items()}
    # Raw-byte identity gates run before parsing any public event records.
    require_hash(args.manifest, MANIFEST_SHA, "official public15 manifest")
    require_hash(args.gt, GT_SHA, "official public15 GT")
    scorer = import_scorer()
    by_id = check_manifest(load(args.manifest))
    arms = {}
    for arm in ENTRYPOINTS:
        predictions_path = getattr(args, arm + "_predictions")
        status_path = getattr(args, arm + "_run_status")
        receipt_path = getattr(args, arm + "_receipt")
        # The copied scorer performs exactly the frozen event-format validation.
        pred = scorer.load_events(predictions_path, by_id)
        status = load(status_path)
        count = check_status(status, by_id, pred)
        timing = check_receipt(load(receipt_path), arm, hashes_before[f"{arm}_predictions"], hashes_before[f"{arm}_run_status"], status)
        arms[arm] = {"predictions_path": predictions_path, "status_path": status_path,
                     "prediction_count": count, "timing": timing}
    require(args.official_run_status.resolve() != args.p1_run_status.resolve(), "Arms share one status file")
    require(args.official_receipt.resolve() != args.p1_receipt.resolve(), "Arms share one receipt file")
    results = {}
    for arm, info in arms.items():
        result = scorer.evaluate(args.manifest, args.gt, info["predictions_path"], info["status_path"])
        require(result["performance"]["complete_run_verified"] is True, "Frozen scorer completion check failed")
        require(result["aggregate_event_metrics"]["predictions"] == info["prediction_count"],
                "Frozen scorer prediction count differs from wrapper gate")
        results[arm] = result  # Preserve the frozen scorer result without modification.
    require(hashes_before == {key: sha(path) for key, path in source_paths.items()}, "Inputs changed during scoring")
    require(hashes_before["manifest"] == MANIFEST_SHA and hashes_before["ground_truth"] == GT_SHA
            and hashes_before["frozen_scorer"] == SCORER_SHA, "Frozen source identity changed")
    summary = {
        "schema": "public15_two_arm_local_reproduction.v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "Already exposed official public15 development/regression reference; local reproduction, not hidden official score or independent generalization.",
        "fixed_video_ids": list(PUBLIC_FRAMES), "video_count": 15, "frame_count": TOTAL_FRAMES,
        "frozen_scorer_sha256": SCORER_SHA,
        "rules_unchanged": results["official"]["rules"],
        "arms": {arm: {"entrypoint": ENTRYPOINTS[arm], "aggregate_event_metrics": results[arm]["aggregate_event_metrics"],
                       "per_angle": results[arm]["per_angle"], "scores_local_reproduction": results[arm]["scores"],
                       "matched_error_summary": error_summary(results[arm]), "timing_and_resources": arms[arm]["timing"],
                       "warnings": results[arm]["warnings"], "detailed_result_file": f"{arm}_public_score.json"}
                 for arm in ENTRYPOINTS},
        "comparison_p1_minus_official": {
            "aggregate_event_metrics": {key: results["p1"]["aggregate_event_metrics"][key] - results["official"]["aggregate_event_metrics"][key]
                                        for key in ("tp", "fp", "fn", "precision", "recall", "f1")},
            "timing_seconds": {key: arms["p1"]["timing"][key] - arms["official"]["timing"][key]
                               for key in ("framework_infer_seconds", "framework_prepare_seconds",
                                           "framework_total_seconds_including_prepare", "runner_process_wall_seconds")},
        },
        "limitations": [
            "Frozen ignore-neighborhood handling is a documented local assumption; it is not verified against a hidden official scorer.",
            "Frame/XY matching is unchanged. Native PTS is not used by this frozen scorer; no frame-to-ms conversion is made.",
            "Single runs provide measured costs, not variance estimates or guaranteed speedup. Sampled resource peaks may miss transients.",
            "The frozen result's legacy end_to_end_fps_including_prepare name refers only to framework total, not complete process or batch wall time.",
        ],
    }
    # Output is created only after both arms and all immutable inputs pass.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for arm, result in results.items():
        save(args.output_dir / f"{arm}_public_score.json", result)
    save(args.output_dir / "summary.json", summary)
    outputs = {name: sha(args.output_dir / name) for name in ("official_public_score.json", "p1_public_score.json", "summary.json")}
    save(args.output_dir / "receipt.json", {
        "schema": "public15_evaluation_receipt.v1", "completed": True,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs": {key: {"path": str(path.resolve()), "sha256": hashes_before[key]} for key, path in source_paths.items()},
        "output_sha256": outputs, "scorer_copied_byte_for_byte": True,
        "full_process_timing_source": "Each arm's hash-linked public15_arm_receipt.v1.process_wall_seconds only",
        "models_invoked": 0, "training_runs": 0,
    })
    return {"completed": True, "output_dir": str(args.output_dir.resolve()), "output_sha256": outputs,
            "local_scores": {arm: results[arm]["scores"] for arm in ENTRYPOINTS}}


def self_test():
    """Small synthetic checks only: no original GT or real predictions are read."""
    scorer = import_scorer()
    checks = []

    def check(name, condition):
        require(condition, f"Self-test failed: {name}")
        checks.append(name)

    def rejected(name, operation):
        try:
            operation()
        except (ValueError, TypeError, KeyError):
            checks.append(name)
        else:
            raise AssertionError(f"Self-test failed to reject: {name}")

    def event(frame=10, x=100.0, y=100.0, valid=True):
        return {"video_id": "v000001", "frame_id": frame, "x": x, "y": y, "valid": valid}

    check("frozen_inclusive_boundaries", scorer.matches(event(11, 130, 140), event())
          and not scorer.matches(event(12), event()) and not scorer.matches(event(10, 150.001), event()))
    maximum = scorer.score_events([event(x=140), event(x=60)], [event(x=100), event(x=180)])
    check("maximum_cardinality_not_greedy", (maximum["tp"], maximum["fp"], maximum["fn"]) == (2, 0, 0))
    ignored = scorer.score_events([event(x=140), event(x=60)], [event(), event(x=180, valid=False)])
    check("valid_priority_then_local_ignore", (ignored["tp"], ignored["fp"], ignored["ignored_predictions"]) == (1, 0, 1))
    duplicate = scorer.score_events([event(), event()], [event()])
    check("duplicates_are_not_silently_removed", (duplicate["tp"], duplicate["fp"]) == (1, 1))
    # Keep disposable fixtures in the authorized workspace rather than the
    # desktop runtime's inaccessible redirected Windows TEMP directory.
    with tempfile.TemporaryDirectory(prefix="public15-eval-check-", dir=Path(__file__).parent) as temp:
        folder = Path(temp)
        synthetic_manifest = {"name": "synthetic-not-public-results", "videos": [
            {"video_id": vid, "n_frames": count, "width": 1920, "height": 1080,
             "angle": "0度" if i < 5 else "45度" if i < 12 else "90度"}
            for i, (vid, count) in enumerate(PUBLIC_FRAMES.items())]}
        by_id = check_manifest(synthetic_manifest)
        altered = deepcopy(synthetic_manifest)
        altered["videos"][0]["video_id"] = "protected_or_unknown"
        rejected("wrong_manifest_id_rejected", lambda: check_manifest(altered))
        altered_frames = deepcopy(synthetic_manifest)
        altered_frames["videos"][0]["n_frames"] += 1
        rejected("wrong_manifest_frame_count_rejected", lambda: check_manifest(altered_frames))
        manifest_path, gt_path, pred_path, status_path = [folder / name for name in ("manifest.json", "gt.jsonl", "pred.jsonl", "status.json")]
        save(manifest_path, synthetic_manifest)
        gt_path.write_text(json.dumps(event()) + "\n", encoding="utf-8")
        pred_path.write_text(json.dumps(event(11, 130, 140)) + "\n", encoding="utf-8")
        rejected("synthetic_manifest_rejected_by_official_byte_gate", lambda: require_hash(manifest_path, MANIFEST_SHA, "manifest"))
        rejected("synthetic_gt_rejected_by_official_byte_gate", lambda: require_hash(gt_path, GT_SHA, "GT"))
        predictions = scorer.load_events(pred_path, by_id)
        status = {"status": "ok", "videos": [
            {"video_id": vid, "status": "ok", "frames": count, "predictions": 1 if vid == "v000001" else 0}
            for vid, count in PUBLIC_FRAMES.items()],
            "totals": {"videos": 15, "ok": 15, "failed": 0, "skipped": 0, "cpu_fallback": 0, "frames": 2109, "predictions": 1},
            "validation": {"n_errors": 0, "n_lines": 1, "errors": []},
            "solution_info": {"backend": "tensorrt_cached"},
            "timing": {"prepare_sec": 2.0, "engine_build_sec": 0.0, "infer_sec": 10.0, "total_sec": 12.0},
            "performance": {"total_frames": 2109, "infer_sec": 10.0, "infer_fps": 210.9}}
        check("complete_synthetic_status", check_status(status, by_id, predictions) == 1)
        for name, mutate in (
            ("incomplete_video_rejected", lambda s: s["videos"][0].update(status="failed")),
            ("duplicate_status_id_rejected", lambda s: s["videos"][0].update(video_id="v000010")),
            ("cpu_fallback_rejected", lambda s: s["videos"][0].update(cpu_fallback=True)),
            ("format_report_error_rejected", lambda s: s["validation"].update(n_errors=1)),
            ("count_mismatch_rejected", lambda s: s["totals"].update(predictions=2)),
            ("nonfinite_time_rejected", lambda s: s["timing"].update(infer_sec=float("nan"))),
            ("wrong_backend_rejected", lambda s: s["solution_info"].update(backend="onnxruntime")),
            ("engine_build_rejected", lambda s: s["timing"].update(engine_build_sec=1.0)),
        ):
            bad = deepcopy(status)
            mutate(bad)
            rejected(name, lambda bad=bad: check_status(bad, by_id, predictions))
        save(status_path, status)
        peaks = {"sample_interval_seconds": 1, "process_tree_rss_mb_peak": None,
                 "device_memory_used_mb_peak": None, "device_gpu_utilization_percent_peak": None, "scope": "synthetic sampled observations"}
        receipt = {"schema": "public15_arm_receipt.v1", "completed": True, "exit_code": 0,
                   "predictions_sha256": sha(pred_path), "run_status_sha256": sha(status_path),
                   "input_manifest_sha256": MANIFEST_SHA, "entrypoint": ENTRYPOINTS["official"],
                   "decoder": "gpu", "engine_sha256": ENGINE_SHA, "process_wall_seconds": 14.0,
                   "resource_observed_peaks": peaks}
        timing = check_receipt(receipt, "official", sha(pred_path), sha(status_path), status)
        check("process_timing_taken_only_from_receipt", timing["runner_process_wall_seconds"] == 14.0
              and timing["framework_total_seconds_including_prepare"] == 12.0)
        for name, changes in (("receipt_hash_mismatch_rejected", {"predictions_sha256": "0" * 64}),
                              ("wrong_arm_entrypoint_rejected", {"entrypoint": ENTRYPOINTS["p1"]}),
                              ("failed_receipt_rejected", {"completed": False}),
                              ("missing_process_time_rejected", {"process_wall_seconds": None})):
            bad = {**receipt, **changes}
            rejected(name, lambda bad=bad: check_receipt(bad, "official", sha(pred_path), sha(status_path), status))
        # Exercise the frozen evaluate() entrypoint as well as its matching helper.
        result = scorer.evaluate(manifest_path, gt_path, pred_path, status_path)
        check("frozen_evaluate_integration", result["aggregate_event_metrics"]["tp"] == 1
              and result["per_video"][0]["matches"][0]["frame_error"] == 1
              and result["per_video"][0]["matches"][0]["position_error_px"] == 50.0
              and result["performance"]["complete_run_verified"] is True)
        pred_path.write_text(json.dumps(event(frame=125)) + "\n", encoding="utf-8")
        rejected("frozen_loader_rejects_out_of_bounds", lambda: scorer.load_events(pred_path, by_id))
    return {"schema": "public15_evaluator_synthetic_checks.v1", "passed": True,
            "checks_passed": len(checks), "checks": checks, "scorer_sha256": sha(SCORER_PATH),
            "wrapper_sha256": sha(Path(__file__)), "real_gt_read": False,
            "real_run_outputs_read": False, "models_invoked": 0, "training_runs": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--manifest", type=Path, default=PREPARE / "cache/public15/manifest.json")
    parser.add_argument("--gt", type=Path, default=PREPARE / "cache/public15/gt_public.jsonl")
    parser.add_argument("--output-dir", type=Path)
    for arm in ENTRYPOINTS:
        parser.add_argument(f"--{arm}-predictions", type=Path)
        parser.add_argument(f"--{arm}-run-status", type=Path)
        parser.add_argument(f"--{arm}-receipt", type=Path)
    args = parser.parse_args()
    try:
        if args.self_test:
            result = self_test()
        else:
            require(args.output_dir is not None, "--output-dir is required")
            result = evaluate(args)
    except (ValueError, KeyError, TypeError, OSError, AssertionError) as exc:
        print(json.dumps({"completed": False, "error_type": type(exc).__name__, "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
