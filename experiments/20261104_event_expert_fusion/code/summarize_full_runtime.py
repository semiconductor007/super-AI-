"""Score the completed public15 two-arm run with the existing frozen scorer."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PLAN = EXP / "analysis/public_comparison_plan_v001.json"
BUNDLE = EXP / "runs/packet_v002/bundle"
HELPER = ROOT / "experiments/20261103_public15_baseline/code/evaluate_public15.py"
ARMS = ("P1", "SPATIAL")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def provenance(path):
    return dict(path=str(path.resolve()), sha256=sha(path))


def spatial_summary(folder, expected_ids, arm_receipt):
    paths = sorted((folder / "event_expert_fusion").glob("*.json"))
    assert {p.stem for p in paths} == set(expected_ids)
    expected_hashes = arm_receipt["spatial_validation"]["receipt_sha256"]
    assert {p.name: sha(p) for p in paths} == expected_hashes
    rows = [read(p) for p in paths]
    stages, dispositions, reference_branches = Counter(), Counter(), Counter()
    for row in rows:
        assert row["video_id"] in expected_ids and row["decision_mode"] == "spatial"
        assert row["native_clock"]["fps_estimation_used"] is False
        stages.update(row["spatial_timing_seconds"])
        dispositions.update(row["spatial_dispositions"])
        reference = row["reference"]
        if reference["status"] == "available":
            selected = next(a for a in reference["attempts"] if a["frame_id"] == reference["selected_frame_id"])
            reference_branches[selected["branch"]] += 1
        else:
            reference_branches["unavailable"] += 1
    count_keys = ("raw_observations", "precooldown_candidates", "parent_outputs", "dense_spatial_centers",
                  "full_candidates", "selected_events")
    return dict(videos=len(rows), counts={key: sum(r[key] for r in rows) for key in count_keys},
        reference_branch_video_counts=dict(reference_branches),
        table_reference_available_videos=sum(r["reference"]["status"] == "available" for r in rows),
        table_model_calls=sum(len(r["reference"]["attempts"]) for r in rows),
        videos_with_inferred_3d=sum(r["spatial_dispositions"].get("inferred", 0) > 0 for r in rows),
        spatial_window_dispositions=dict(dispositions), spatial_stage_seconds_sum=dict(stages),
        event_decision_seconds_sum=sum(r["event_decision_seconds"] for r in rows),
        native_pts_index_seconds_sum=sum(r["native_clock"]["pts_index_seconds"] for r in rows),
        all_per_video_spatial_caches_released=all(r["spatial_resources"]["per_video_caches_released"] for r in rows),
        peak_retained_gray_bytes=max(r["spatial_resources"]["retained_gray_bytes"] for r in rows),
        peak_retained_reference_rgb_bytes=max(r["spatial_resources"]["retained_reference_rgb_bytes"] for r in rows),
        interpretation="Inferred 3D means finite computation, not verified physical accuracy; stage costs are measured diagnostics, not model-only FPS",
        per_video=[dict(video_id=r["video_id"],
            **{key: r[key] for key in count_keys}, reference_status=r["reference"]["status"],
            reference_frame=r["reference"]["selected_frame_id"], spatial_dispositions=r["spatial_dispositions"],
            spatial_stage_seconds=r["spatial_timing_seconds"], event_decision_seconds=r["event_decision_seconds"],
            native_pts_index_seconds=r["native_clock"]["pts_index_seconds"],
            diagnostic_video_wall_seconds=r["video_wall_seconds"]) for r in rows],
        sources=[provenance(p) for p in paths])


def summarize(run_root, output):
    plan = read(PLAN)
    assert plan["current_arms"] == list(ARMS) and plan["protected33_used"] is False
    packet = read(BUNDLE.parent / "receipt.json")
    assert sha(BUNDLE / "PAYLOAD_MANIFEST.json") == packet["payload_manifest_sha256"]
    payload = {r["path"]: r for r in read(BUNDLE / "PAYLOAD_MANIFEST.json")["files"]}
    assert sha(PLAN) == sha(BUNDLE / "data/public_comparison_plan.json") == payload["data/public_comparison_plan.json"]["sha256"]
    assert sha(BUNDLE / "data/full_runtime_plan.json") == packet["plan_sha256"]
    runtime_plan = read(BUNDLE / "data/full_runtime_plan.json")
    assert runtime_plan["arm_order"] == list(ARMS) and runtime_plan["expected"] == dict(videos=15, frames=2109)
    source_paths = {name: ROOT / row["path"] for name, row in plan["sources"].items()}
    for name, path in source_paths.items():
        assert sha(path) == plan["sources"][name]["sha256"], "Frozen scoring source changed: " + name
    helper = load_module("full_runtime_public_checks", HELPER)
    scorer = helper.import_scorer()
    assert helper.SCORER_PATH.resolve() == source_paths["scorer"].resolve()
    by_id = helper.check_manifest(read(source_paths["manifest"]))
    batch_path = run_root / "batch_receipt.json"
    batch = read(batch_path)
    assert batch["completed"] is True and batch["exit_code"] == 0 and batch["model_runs_started"] == 2
    assert batch["GT_read"] is False and batch["training_runs"] == batch["scoring_runs"] == 0
    assert [row["arm"] for row in batch["arms"]] == list(ARMS)
    run_plan = read(run_root / "plan.json")
    arm_data, input_paths = {}, [Path(__file__), HELPER, PLAN, BUNDLE / "data/public_comparison_plan.json",
        BUNDLE / "data/full_runtime_plan.json", BUNDLE / "PAYLOAD_MANIFEST.json", BUNDLE.parent / "receipt.json",
        batch_path, run_root / "plan.json", *source_paths.values()]
    # Complete both arms and verify provenance before the first scoring call.
    for arm, batch_arm in zip(ARMS, batch["arms"]):
        folder = run_root / arm
        receipt_path, status_path, pred_path = (folder / n for n in ("arm_receipt.json", "run_status.json", "predictions.jsonl"))
        receipt, status = read(receipt_path), read(status_path)
        assert receipt == batch_arm and receipt["completed"] is True and receipt["exit_code"] == 0
        assert receipt["stop_reason"] is None
        assert receipt["predictions_sha256"] == sha(pred_path) and receipt["run_status_sha256"] == sha(status_path)
        assert (folder / "console.exit_code.txt").read_text(encoding="ascii").strip() == "0"
        cmd = run_plan["commands"][arm]
        assert cmd[cmd.index("--solution") + 1] == runtime_plan["arms"][arm]
        assert cmd[cmd.index("--decoder") + 1] == "gpu"
        predictions = scorer.load_events(pred_path, by_id)
        helper.check_status(status, by_id, predictions)
        assert helper.finite(receipt["process_wall_seconds"], positive=True)
        assert receipt["process_wall_seconds"] + .101 >= status["timing"]["total_sec"]
        assert receipt["timing"] == status["timing"] and receipt["performance"] == status["performance"]
        if arm == "SPATIAL":
            actual = status["solution_info"]["event_expert_fusion"]
            assert actual["decision_mode"] == "spatial" and actual["head_assets"] == runtime_plan["head_assets"]
        arm_data[arm] = dict(receipt=receipt, status=status, predictions_path=pred_path, status_path=status_path)
        input_paths += [receipt_path, status_path, pred_path, folder / "console.exit_code.txt",
                        folder / "console.process.json", folder / "resource_samples.jsonl"]
    spatial = spatial_summary(run_root / "SPATIAL", by_id, arm_data["SPATIAL"]["receipt"])
    historical = read(source_paths["historical_public_score"])
    assert {key: historical["pooled"][key] for key in ("tp", "fp", "fn")} == plan["reported_historical_counts"]
    historical_accuracy = sum(r["f1"] * 25 for r in historical["by_angle"].values())
    assert abs(historical_accuracy - plan["reported_historical_accuracy_out_of75"]) < 1e-10
    results = {}
    for arm, info in arm_data.items():
        result = scorer.evaluate(source_paths["manifest"], source_paths["public_gt"],
                                 info["predictions_path"], info["status_path"])
        assert result["performance"]["complete_run_verified"] is True
        results[arm] = result
        save(output / (arm + "_public_score.json"), result)
    metrics = ("tp", "fp", "fn", "predictions", "ignored_predictions", "f1")
    p1_rows = {r["video_id"]: r for r in results["P1"]["per_video"]}
    status_rows = {arm: {r["video_id"]: r for r in info["status"]["videos"]} for arm, info in arm_data.items()}
    deltas = [dict(video_id=row["video_id"], angle=row["angle"],
        P1={k: p1_rows[row["video_id"]][k] for k in metrics}, SPATIAL={k: row[k] for k in metrics},
        delta_spatial_minus_p1={k: row[k]-p1_rows[row["video_id"]][k] for k in metrics},
        official_video_seconds={arm: status_rows[arm][row["video_id"]]["sec"] for arm in ARMS})
        for row in results["SPATIAL"]["per_video"]]
    arm_summaries = {}
    for arm, result in results.items():
        info = arm_data[arm]
        arm_summaries[arm] = dict(aggregate_event_metrics=result["aggregate_event_metrics"],
            per_angle=result["per_angle"], scores_local_reproduction=result["scores"],
            actual_official_performance=result["performance"],
            process_wall_seconds=info["receipt"]["process_wall_seconds"],
            resource_observed_peaks=info["receipt"]["resource_observed_peaks"],
            matched_errors=helper.error_summary(result), warnings=result["warnings"],
            raw_prediction_source=provenance(info["predictions_path"]),
            raw_run_status_source=provenance(info["status_path"]))
    report = dict(completed=True, generated_at_utc=datetime.now(timezone.utc).isoformat(),
        scope="Exposed official public15 local reproduction; no hidden score or independent generalization claim",
        comparison_plan_sha256=sha(PLAN), videos=15, frames=2109, arms=arm_summaries,
        aggregate_delta_spatial_minus_p1={k: results["SPATIAL"]["aggregate_event_metrics"][k] -
            results["P1"]["aggregate_event_metrics"][k] for k in metrics},
        score_delta_spatial_minus_p1={k: None if any(results[a]["scores"][k] is None for a in ARMS) else
            results["SPATIAL"]["scores"][k]-results["P1"]["scores"][k] for k in results["P1"]["scores"]},
        per_video_deltas=deltas, spatial=spatial, batch_wall_seconds=batch["batch_wall_seconds"],
        historical_reference=dict(counts=plan["reported_historical_counts"], accuracy_out_of_75=historical_accuracy,
            source=provenance(source_paths["historical_public_score"]), semantics=plan["historical_reference"],
            current_spatial_accuracy_minus_historical=results["SPATIAL"]["scores"]["accuracy_out_of_75"]-historical_accuracy,
            infer_fps=None, speed_score=None, total_score=None, new_inference_runs=0),
        cost_boundaries=dict(infer="Official runner: includes all frame processing and EOF spatial decode, SHA, registration, lifting, decisions and receipt writes; excludes prepare",
            process="Actual subprocess wall includes startup and run.py validation; excludes outer preflight and packaging",
            batch="Actual outer batch wall, including checks; no invented model-only FPS",
            resources="One-second sampled process-tree RSS and GPU0 device-wide observations; may miss transients",
            spatial_stages="extract_total_wall includes the other extraction stage clocks; do not add it to them"),
        input_sources=[provenance(p) for p in input_paths], scoring_runs=2, training_runs=0,
        model_runs_this_summary=0, protected33_used=False,
        limitations=["Frozen scorer uses +/-1 frame and <=50px; public ignore handling remains its documented local assumption",
                     "Per-angle F1 contributions sum to accuracy/75; pooled F1 is a separate diagnostic",
                     "Single fixed-order runs measure cost; they do not establish a repeatable speedup",
                     "The frozen scorer's legacy evaluation_scope text does not make this exposed development set independent"])
    save(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, completed=False, exit_code=1)
    try:
        report = summarize(args.run_root.resolve(), args.output)
        status.update(completed=True, exit_code=0, scoring_runs=2)
        print(json.dumps({arm: row["scores_local_reproduction"] for arm, row in report["arms"].items()}), flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
