"""Summarize four completed public15 arms with the unchanged frozen scorer.

Reads collected evidence only. No fitting, model inference, decoding, threshold
search, SSH or protected33 access. Scores are exposed-public local reproduction.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261104_event_expert_fusion/code/summarize_full_runtime.py"
spec = importlib.util.spec_from_file_location("previous_full_runtime_summary", PREVIOUS)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
read, sha, save = previous.read, previous.sha, previous.save
load_module, provenance = previous.load_module, previous.provenance
PLAN = EXP / "analysis/public_comparison_plan_v001.json"
BUNDLE = EXP / "runs/packet_v001/bundle"
HELPER = ROOT / "experiments/20261103_public15_baseline/code/evaluate_public15.py"
ARMS = ("P1", "SPATIAL_PARENT", "SPATIAL_FAST", "TRAJECTORY")
SPATIAL_ARMS = ("SPATIAL_PARENT", "SPATIAL_FAST")
METRICS = ("tp", "fp", "fn", "predictions", "ignored_predictions", "f1")


def trajectory_summary(folder, expected_ids, arm_receipt):
    paths = sorted((folder / "event_runtime_fast_trajectory").glob("*.json"))
    assert {p.stem for p in paths} == set(expected_ids)
    assert {p.name: sha(p) for p in paths} == arm_receipt["trajectory_validation"]["receipt_sha256"]
    rows = [read(p) for p in paths]
    for row in rows:
        assert row["decision_mode"] == "trajectory"
        assert row["native_clock"]["fps_estimation_used"] is False
        assert row["table_model_calls"] == row["lifting_model_calls"] == 0
        assert row["spatial_redecode"] is False
    count_keys = ("raw_observations", "precooldown_candidates", "parent_outputs",
                  "full_candidates", "selected_events")
    return dict(videos=len(rows), counts={k: sum(r[k] for r in rows) for k in count_keys},
        event_decision_seconds_sum=sum(r["event_decision_seconds"] for r in rows),
        native_pts_index_seconds_sum=sum(r["native_clock"]["pts_index_seconds"] for r in rows),
        table_model_calls=0, lifting_model_calls=0, spatial_redecode=False,
        per_video=[dict(video_id=r["video_id"], **{k: r[k] for k in count_keys},
            event_decision_seconds=r["event_decision_seconds"],
            native_pts_index_seconds=r["native_clock"]["pts_index_seconds"],
            diagnostic_video_wall_seconds=r["video_wall_seconds"]) for r in rows],
        sources=[provenance(p) for p in paths])


def numeric_delta(after, before, keys):
    return {k: None if after[k] is None or before[k] is None else after[k] - before[k]
            for k in keys}


def pair_summary(after, before, results, arm_data):
    a, b = results[after], results[before]
    at, bt = arm_data[after]["status"]["timing"], arm_data[before]["status"]["timing"]
    by_angle = {r["angle"]: r for r in b["per_angle"]}
    return dict(after=after, before=before,
        aggregate_delta=numeric_delta(a["aggregate_event_metrics"], b["aggregate_event_metrics"], METRICS),
        score_delta=numeric_delta(a["scores"], b["scores"], a["scores"]),
        per_angle_delta=[dict(angle=r["angle"], **numeric_delta(r, by_angle[r["angle"]],
            ("tp", "fp", "fn", "f1", "accuracy_points"))) for r in a["per_angle"]],
        official_timing_seconds_delta=numeric_delta(at, bt, at),
        infer_fps_delta=a["performance"]["primary_fps"] - b["performance"]["primary_fps"],
        child_process_wall_seconds_delta=arm_data[after]["receipt"]["process_wall_seconds"] -
            arm_data[before]["receipt"]["process_wall_seconds"],
        observed_infer_time_ratio_before_over_after=bt["infer_sec"] / at["infer_sec"],
        interpretation="Single fixed-order measured comparison; time ratio is not a repeatability claim")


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
    helper = load_module("runtime_cost_public_checks", HELPER)
    scorer = helper.import_scorer()
    assert helper.SCORER_PATH.resolve() == source_paths["scorer"].resolve()
    by_id = helper.check_manifest(read(source_paths["manifest"]))
    batch_path = run_root / "batch_receipt.json"
    batch = read(batch_path)
    assert batch["completed"] is True and batch["exit_code"] == 0 and batch["model_runs_started"] == len(ARMS)
    assert batch["GT_read"] is False and batch["protected33_used"] is False
    assert batch["training_runs"] == batch["scoring_runs"] == 0
    assert [row["arm"] for row in batch["arms"]] == list(ARMS)
    assert batch["frozen_parent_before"] == batch["frozen_parent_after"]
    assert batch["frozen_parent_before"]["manifest_sha256"] == runtime_plan["frozen_parent"]["manifest_sha256"]
    assert batch["frozen_parent_before"]["verified_files"] == runtime_plan["frozen_parent"]["runtime_files"]
    run_plan = read(run_root / "plan.json")
    arm_data = {}
    input_paths = [Path(__file__), PREVIOUS, HELPER, PLAN, BUNDLE / "data/public_comparison_plan.json",
        BUNDLE / "data/full_runtime_plan.json", BUNDLE / "PAYLOAD_MANIFEST.json", BUNDLE.parent / "receipt.json",
        batch_path, run_root / "plan.json", *source_paths.values()]
    # Finish all four identity/completion checks before the first scoring call.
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
        if arm == "SPATIAL_PARENT":
            assert cmd[2] == runtime_plan["frozen_parent"]["server_bundle"] + "/version/participant/pingpang/run.py"
        predictions = scorer.load_events(pred_path, by_id)
        helper.check_status(status, by_id, predictions)
        assert helper.finite(receipt["process_wall_seconds"], positive=True)
        assert receipt["process_wall_seconds"] + .101 >= status["timing"]["total_sec"]
        assert receipt["timing"] == status["timing"] and receipt["performance"] == status["performance"]
        if arm in SPATIAL_ARMS:
            actual = status["solution_info"]["event_expert_fusion"]
            assert actual["decision_mode"] == "spatial" and actual["head_assets"] == runtime_plan["head_assets"]
        elif arm == "TRAJECTORY":
            actual = status["solution_info"]["event_runtime_fast"]
            assert actual["decision_mode"] == "trajectory" and actual["head_assets"] == runtime_plan["trajectory_head_assets"]
            assert actual["table_model_loaded"] is actual["lifting_model_loaded"] is actual["spatial_redecode"] is False
        arm_data[arm] = dict(receipt=receipt, status=status, predictions_path=pred_path, status_path=status_path)
        input_paths += [receipt_path, status_path, pred_path, folder / "console.exit_code.txt",
                        folder / "console.process.json", folder / "resource_samples.jsonl"]
    spatial = {arm: previous.spatial_summary(run_root / arm, by_id, arm_data[arm]["receipt"])
               for arm in SPATIAL_ARMS}
    trajectory = trajectory_summary(run_root / "TRAJECTORY", by_id, arm_data["TRAJECTORY"]["receipt"])
    identity_path = run_root / "spatial_identity_comparison.json"
    identity = read(identity_path)
    assert {r["video_id"] for r in identity["per_video"]} == set(by_id)
    for key, arm in (("parent_predictions", "SPATIAL_PARENT"), ("fast_predictions", "SPATIAL_FAST")):
        assert identity[key] == arm_data[arm]["status"]["totals"]["predictions"]
    input_paths.append(identity_path)
    historical = read(source_paths["historical_public_score"])
    assert {k: historical["pooled"][k] for k in ("tp", "fp", "fn")} == plan["reported_historical_counts"]
    historical_accuracy = sum(r["f1"] * 25 for r in historical["by_angle"].values())
    assert abs(historical_accuracy - plan["reported_historical_accuracy_out_of75"]) < 1e-10
    results = {}
    for arm, info in arm_data.items():
        result = scorer.evaluate(source_paths["manifest"], source_paths["public_gt"],
                                 info["predictions_path"], info["status_path"])
        assert result["performance"]["complete_run_verified"] is True
        results[arm] = result
        save(output / (arm + "_public_score.json"), result)
    arm_summaries = {}
    for arm, result in results.items():
        info, timing = arm_data[arm], arm_data[arm]["status"]["timing"]
        arm_summaries[arm] = dict(aggregate_event_metrics=result["aggregate_event_metrics"],
            per_angle=result["per_angle"], scores_local_reproduction=result["scores"],
            actual_official_performance=result["performance"], official_timing_seconds=timing,
            process_wall_seconds=info["receipt"]["process_wall_seconds"],
            resource_observed_peaks=info["receipt"]["resource_observed_peaks"],
            matched_errors=helper.error_summary(result), warnings=result["warnings"],
            raw_prediction_source=provenance(info["predictions_path"]),
            raw_run_status_source=provenance(info["status_path"]))
    score_rows = {a: {r["video_id"]: r for r in results[a]["per_video"]} for a in ARMS}
    status_rows = {a: {r["video_id"]: r for r in arm_data[a]["status"]["videos"]} for a in ARMS}
    per_video = [dict(video_id=vid, angle=by_id[vid]["angle"],
        arms={a: {k: score_rows[a][vid][k] for k in METRICS} for a in ARMS},
        delta_from_p1={a: numeric_delta(score_rows[a][vid], score_rows["P1"][vid], METRICS) for a in ARMS[1:]},
        official_video_seconds={a: status_rows[a][vid]["sec"] for a in ARMS}) for vid in by_id]
    pairs = [(a, "P1") for a in ARMS[1:]] + [("SPATIAL_FAST", "SPATIAL_PARENT"), ("TRAJECTORY", "SPATIAL_FAST")]
    stage_before = spatial["SPATIAL_PARENT"]["spatial_stage_seconds_sum"]
    stage_after = spatial["SPATIAL_FAST"]["spatial_stage_seconds_sum"]
    stage_delta = {k: stage_after.get(k, 0) - stage_before.get(k, 0) for k in sorted(set(stage_before) | set(stage_after))}
    report = dict(completed=True, generated_at_utc=datetime.now(timezone.utc).isoformat(),
        scope="Exposed official public15 local reproduction; not hidden official result or independent generalization",
        comparison_plan_sha256=sha(PLAN), videos_per_arm=15, frames_per_arm=2109, arms=arm_summaries,
        comparisons={a + "_minus_" + b: pair_summary(a, b, results, arm_data) for a, b in pairs},
        per_video=per_video, spatial=spatial, trajectory=trajectory,
        spatial_stage_seconds_delta_fast_minus_parent=stage_delta,
        spatial_parent_fast_identity=identity,
        spatial_parent_fast_identity_summary=dict(
            same_selected_frame_xy=identity["same_selected_frame_xy"], same_frame_order=identity["same_frame_order"],
            changed_xy_events=len(identity["xy_changes"]), removed_frames=len(identity["removed_frames"]),
            added_frames=len(identity["added_frames"]),
            exact_reference_videos=sum(r["reference_exact"] for r in identity["per_video"]),
            reference_numeric_change_count=sum(len(r["reference_numeric_changes"]) for r in identity["per_video"]),
            reference_structural_change_count=sum(len(r["reference_structural_changes"]) for r in identity["per_video"]),
            max_reference_numeric_difference=max(r["max_reference_numeric_difference"] for r in identity["per_video"]),
            same_disposition_count_videos=sum(r["spatial_disposition_counts_equal"] for r in identity["per_video"]),
            source=provenance(identity_path)),
        batch_wall_seconds=batch["batch_wall_seconds"],
        historical_reference=dict(counts=plan["reported_historical_counts"], accuracy_out_of_75=historical_accuracy,
            source=provenance(source_paths["historical_public_score"]), semantics=plan["historical_reference"],
            current_accuracy_minus_historical={a: results[a]["scores"]["accuracy_out_of_75"] - historical_accuracy for a in ARMS},
            infer_fps=None, speed_score=None, total_score=None, new_inference_runs=0),
        cost_boundaries=dict(infer="Actual official inference loop, including EOF decisions and spatial work when used; excludes prepare",
            process="Actual child run.py wall includes process startup and validation, excludes outer preflight and packaging",
            batch="Measured batch wall includes checks, not collection or local scoring",
            resources="One-second sampled process-tree RSS and GPU0 device-wide observations, not exact allocation peaks",
            spatial_stages="extract_total_wall contains the extraction stage clocks; do not sum it with them",
            score="Primary performance score uses official infer_fps; conservative_total_including_prepare is only a diagnostic"),
        input_sources=[provenance(p) for p in input_paths], scoring_runs=len(ARMS), training_runs=0,
        model_runs_this_summary=0, protected33_used=False,
        limitations=["Frozen scorer matches +/-1 frame and <=50px; public ignore handling remains its documented local assumption",
            "Per-angle F1 contributions sum to accuracy/75; pooled F1 is a separate diagnostic",
            "One fixed-order run per arm measures actual cost, not repeatable speedup",
            "Parent-fast reference/disposition comparison does not prove full3D array identity; cross-run detector drift can confound it",
            "Legacy scorer evaluation_scope wording does not make this exposed development set independent"])
    save(output / "summary.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True, help="Collected extracted/runs/public15_v001")
    parser.add_argument("--output", type=Path, required=True, help="Fresh local scoring output directory")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, completed=False, exit_code=1)
    try:
        report = summarize(args.run_root.resolve(), args.output)
        status.update(completed=True, exit_code=0, scoring_runs=len(ARMS))
        print(json.dumps({a: dict(scores=r["scores_local_reproduction"],
            counts={k: r["aggregate_event_metrics"][k] for k in ("tp", "fp", "fn")},
            infer_fps=r["actual_official_performance"]["primary_fps"],
            timing=r["official_timing_seconds"], child_seconds=r["process_wall_seconds"])
            for a, r in report["arms"].items()}), flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
