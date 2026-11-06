"""Summarize collected receipts and score public15 with the existing frozen scorer.

No inference, decoding, training, fixed10 accuracy scoring, or repeated runtime
contract validation. Worker durations are never added to serial inference time.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SCORING_HELPER = ROOT / "experiments/20261103_public15_baseline/code/evaluate_public15.py"
MANIFEST = ROOT / "experiments/20261103_public15_baseline_prepare/cache/public15/manifest.json"
GT = ROOT / "participant/pingpang/public_data/gt_public.jsonl"
ARMS = ("DENSE_UNION", "STREAMING_3D")
SCOPES = ("public15", "fixed10_cpu")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sums(rows):
    out = Counter()
    for row in rows:
        out.update(row)
    return dict(out)


def spatial_summary(folder, ids):
    rows = []
    for vid in ids:
        receipt = read(folder / "streaming_3d" / (vid + ".json"))
        evidence = read(folder / "streaming_3d" / (vid + "_evidence.json"))
        metrics, timing = evidence["stream_metrics"], evidence["timing_seconds"]
        lifetime = metrics.get("registration_lifetime_sec", 0.)
        wait = metrics["finish_wait_sec"]
        first = metrics.get("first_submit_after_reference_sec")
        last = metrics.get("last_complete_after_reference_sec")
        task_span = None if first is None or last is None else max(0., last - first)
        worker_sum = metrics.get("worker_sum_sec", 0.)
        ratio = worker_sum / task_span if task_span else None
        before_finish = (last is not None and last < lifetime - wait - 1e-6)
        fusion = receipt["fusion_diagnostics"]
        fallback = fusion["exact_2d_fallback"]
        fallback_kind = None
        if fallback:
            fallback_kind = ("no_usable_reference" if evidence["reference"]["status"] != "available" else
                "reference_available_no_inferred_windows" if not evidence["counts"]["inferred_windows"] else
                "reference_and_3d_available_no_valid_nomination")
        rows.append(dict(video_id=vid, frames=receipt["frame_count"],
            reference_status=evidence["reference"]["status"], counts=evidence["counts"],
            model_calls=receipt["public_models"]["counts"],
            model_stage_seconds=receipt["public_models"]["timing_seconds"],
            spatial_stage_seconds=timing,
            serial_blocks_seconds=dict(stream_callbacks=timing["main_add_frame"],
                spatial_finish=receipt["spatial_finish_seconds"], fusion=receipt["fusion_seconds"]),
            native_pts_index_seconds=receipt["native_clock"]["pts_index_seconds"],
            current_2d_decision_seconds=receipt["event_decision_seconds"],
            stream_metrics=metrics,
            overlap_observations=dict(
                submitted_before_last_input=(metrics["first_submission_input_frame"] is not None and
                    metrics["first_submission_input_frame"] < receipt["frame_count"] - 1),
                all_recorded_worker_tasks_completed_before_spatial_finish=before_finish,
                submitted_to_last_completion_seconds=task_span,
                summed_task_duration_over_task_span=ratio,
                overlapping_worker_durations_observed=ratio is not None and ratio > 1.000001,
                reference_to_spatial_finish_start_seconds=max(0., lifetime - wait)),
            resource_policy=evidence["resource_policy"],
            events=dict(two_d=len(receipt["two_d_events"]), three_d=len(receipt["three_d_events"]),
                final=len(receipt["selected"]), added_frames=fusion.get("added_frames", []),
                removed_2d_frames=fusion.get("removed_2d_frames", []), exact_2d_fallback=fallback,
                fallback_kind=fallback_kind,
                fallback_reason=(receipt["three_d_diagnostics"]["reason"] if fallback else None))))
    resource_fields = ("retained_gray_frames", "retained_gray_bytes", "retained_reference_rgb_frames",
                       "retained_reference_rgb_bytes")
    return dict(videos=rows,
        counts=sums(r["counts"] for r in rows), model_calls=sums(r["model_calls"] for r in rows),
        model_stage_seconds=sums(r["model_stage_seconds"] for r in rows),
        spatial_stage_seconds=sums(r["spatial_stage_seconds"] for r in rows),
        serial_blocks_seconds=sums(r["serial_blocks_seconds"] for r in rows),
        reference_statuses=dict(Counter(r["reference_status"] for r in rows)),
        fallback=dict(videos=[r["video_id"] for r in rows if r["events"]["exact_2d_fallback"]],
            kinds={kind:[r["video_id"] for r in rows if r["events"]["fallback_kind"] == kind] for kind in
                ("no_usable_reference", "reference_available_no_inferred_windows", "reference_and_3d_available_no_valid_nomination")},
            reasons=dict(Counter(r["events"]["fallback_reason"] for r in rows if r["events"]["exact_2d_fallback"])),
            server_receipt_verified_exact_current_2d=True),
        overlap=dict(
            videos_with_pre_last_frame_submission=[r["video_id"] for r in rows if r["overlap_observations"]["submitted_before_last_input"]],
            videos_all_worker_tasks_completed_before_spatial_finish=[r["video_id"] for r in rows if r["overlap_observations"]["all_recorded_worker_tasks_completed_before_spatial_finish"]],
            videos_with_overlapping_worker_durations=[r["video_id"] for r in rows if r["overlap_observations"]["overlapping_worker_durations_observed"]],
            registration_lifetime_seconds_sum=sum(r["stream_metrics"].get("registration_lifetime_sec", 0.) for r in rows),
            worker_task_seconds_sum=sum(r["stream_metrics"].get("worker_sum_sec", 0.) for r in rows),
            finish_wait_seconds_sum=sum(r["stream_metrics"]["finish_wait_sec"] for r in rows),
            maximum_live_threads=max(r["stream_metrics"]["maximum_live_threads"] for r in rows),
            maximum_pending=max(r["stream_metrics"]["maximum_pending"] for r in rows),
            all_worker_threads_joined=all(r["stream_metrics"]["worker_threads_joined"] for r in rows),
            definition="Task-duration/span > 1 proves overlapping worker intervals, not acceleration. Completion-before-finish proves work finished before the EOF spatial finish call, not necessarily before decode EOF."),
        own_cache_peaks={key:max(r["resource_policy"][key] for r in rows) for key in resource_fields},
        all_per_video_caches_released=all(r["resource_policy"]["per_video_caches_released"] for r in rows))


def public_scores(run_root, output):
    spec = importlib.util.spec_from_file_location("streaming3d_existing_public_helper", SCORING_HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    scorer = helper.import_scorer()
    helper.require_hash(MANIFEST, helper.MANIFEST_SHA, "public15 manifest")
    helper.require_hash(GT, helper.GT_SHA, "public15 GT")
    scores, full_results = {}, {}
    for arm in ARMS:
        folder = run_root / "public15" / arm
        result = scorer.evaluate(MANIFEST, GT, folder / "predictions.jsonl", folder / "run_status.json")
        save(output / (arm + "_public_score.json"), result)
        full_results[arm] = result
        scores[arm] = dict(event_metrics=result["aggregate_event_metrics"], scores=result["scores"],
            per_angle=result["per_angle"], per_video=[{key:row[key] for key in
                ("video_id", "angle", "tp", "fp", "fn", "predictions", "ignored_predictions")}
                for row in result["per_video"]], warnings=result["warnings"])
    hits = {arm:{(row["video_id"], match["gt_line"]):dict(video_id=row["video_id"],
        gt_line=match["gt_line"], gt_frame=match["gt_frame"])
        for row in full_results[arm]["per_video"] for match in row["matches"]} for arm in ARMS}
    old, new = (hits[arm] for arm in ARMS)
    differences = dict(recovered_gt=[new[key] for key in sorted(new.keys() - old.keys())],
        lost_gt=[old[key] for key in sorted(old.keys() - new.keys())],
        note="Differences in frozen scorer matching assignments; overlapping admissible matches can make identities ambiguous")
    differences.update(recovered_count=len(differences["recovered_gt"]), lost_count=len(differences["lost_gt"]))
    return scores, differences, dict(scorer_sha256=helper.SCORER_SHA, manifest_sha256=helper.MANIFEST_SHA,
                                     public_gt_sha256=helper.GT_SHA)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New summary directory")
    args = parser.parse_args()
    run_root, output = args.run_root.resolve(), args.output.resolve()
    batch = read(run_root / "batch_receipt.json")
    # Consume the already-passed server contracts; do not rerun their validators.
    if not batch["completed"] or batch["exit_code"] or batch["model_runs_started"] != 4:
        raise ValueError("Four-arm batch is not completed; do not score an unfinished run")
    output.mkdir(parents=True, exist_ok=False)
    result = dict(schema="streaming_3d.full_runtime_summary.v1", completed=False,
        generated_utc=datetime.now(timezone.utc).isoformat(), run_root=str(run_root), scopes={},
        new_inference_runs=0, new_decode_runs=0, training_runs=0, fixed10_accuracy_scoring_runs=0,
        public_scoring_runs=2, network_calls=0, protected33_used=False,
        prior_server_contracts_consumed=True, runtime_contracts_rerun=False)
    for scope in SCOPES:
        scope_result = dict(arms={})
        for arm in ARMS:
            folder = run_root / scope / arm
            receipt, status = read(folder / "arm_receipt.json"), read(folder / "run_status.json")
            if not receipt["completed"] or receipt["exit_code"] or receipt["stop_reason"]:
                raise ValueError("Arm receipt is not completed: " + scope + "/" + arm)
            scope_result["arms"][arm] = dict(decoder=receipt["decoder"], timing=status["timing"],
                performance=status["performance"], process_wall_seconds=receipt["process_wall_seconds"],
                official_video_stage_seconds={key:sum(r[key] for r in status["videos"])
                    for key in ("decode_sec", "solution_sec", "write_sec")},
                resources=receipt["resource_observed_peaks"], server_decision_validation=receipt["decision_validation"],
                predictions_sha256=receipt["predictions_sha256"], run_status_sha256=receipt["run_status_sha256"])
            if arm == "STREAMING_3D":
                scope_result["spatial"] = spatial_summary(folder, [r["video_id"] for r in status["videos"]])
        base, candidate = (scope_result["arms"][arm] for arm in ARMS)
        frames, infer = candidate["performance"]["total_frames"], candidate["timing"]["infer_sec"]
        target = frames / 50.
        serial = scope_result["spatial"]["serial_blocks_seconds"]
        direct = sum(serial.values())
        delta = infer - base["timing"]["infer_sec"]
        scope_result["comparison"] = dict(
            infer_seconds_delta=delta, infer_fps_delta=candidate["performance"]["infer_fps"] - base["performance"]["infer_fps"],
            prepare_seconds_delta=candidate["timing"]["prepare_sec"] - base["timing"]["prepare_sec"],
            official_stage_seconds_delta={key:candidate["official_video_stage_seconds"][key] - base["official_video_stage_seconds"][key]
                for key in candidate["official_video_stage_seconds"]},
            measured_disjoint_spatial_main_thread_seconds=direct,
            remaining_cross_run_delta_seconds=delta-direct,
            remaining_delta_note="Includes uninstrumented startup/hash/JSON, differences in decode/2D work, contention and timing precision; not a measured single cause",
            target_50fps=dict(frames=frames, reported_infer_seconds=infer, maximum_infer_seconds=target,
                needed_infer_seconds_saved=max(0., infer-target), needed_fraction_of_current_infer=max(0., infer-target)/infer,
                timing_precision_seconds=.1, public_scoring_speed_scope=scope == "public15",
                note="Uses official full infer duration rounded to 0.1s, not prepare, worker sums, or cached replay; savings are an estimate, not a promised optimization"))
        result["scopes"][scope] = scope_result
    result["public15"], result["public15_gt_changes"], result["public_scoring_identity"] = public_scores(run_root, output)
    result["timing_interpretation"] = dict(
        disjoint_main_thread="stream_callbacks + spatial_finish + fusion are disjoint recorded blocks; excludes initial PTS/media hash and output JSON",
        nested="frame_cache and callback table work are inside stream_callbacks; EOF table, registration drain and lifting are inside spatial_finish",
        model_stages="table prepare/forward/decode and lifting pack/forward are inner measured stages, not extra costs to add to enclosing blocks",
        overlapping="registration_lifetime, worker_task_seconds_sum and extract_total_wall overlap decode/2D; never sum them into inference cost",
        limitations="One fixed-order run per arm; no serial scheduling counterfactual, so observed parallel intervals do not establish an acceleration percentage")
    result["limitations"] = ["Public15 exposed local coordinate regression, not hidden or independent performance",
        "Fixed10 is development deployment runtime/coverage only; no accuracy scoring",
        "Public GPU and fixed10 CPU decoding are separate speed scopes",
        "Device-wide sampled GPU peaks are observations, not exact per-process allocations"]
    result.update(completed=True, source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    save(output / "report.json", result)
    print(json.dumps(dict(completed=True, report=str(output / "report.json"),
        public15={arm:result["public15"][arm]["scores"] for arm in ARMS},
        runtime={scope:result["scopes"][scope]["comparison"] for scope in SCOPES}), ensure_ascii=False))


if __name__ == "__main__":
    main()
