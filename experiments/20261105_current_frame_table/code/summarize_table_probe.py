"""Summarize a completed fixed10 table probe without labels or event scoring."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.util
import math
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKET = EXP / "runs/packet_v003"
BUNDLE = PACKET / "bundle"
sys.path.insert(0, str(BUNDLE / "code"))
from server_table_probe import ARMS, IDS, read, lines, sha, save, validate_arm, validate_decisions

SPATIAL = ROOT / "experiments/20261104_spatial_event_context"
OLD_MANIFEST = SPATIAL / "runs/dataset_v001/manifest.json"
FEATURES = SPATIAL / "versions/v001/participant/pingpang/participant/spatial_event_context_v001/features.py"
RECEIPTS = {"DENSE_UNION": "dense_context_union", "CURRENT_FRAME_TABLE": "current_frame_table"}


def signature(predictions):
    return [{k: row[k] for k in ("video_id", "frame_id", "x", "y")} for row in predictions]


def resource_peaks(path):
    samples = lines(path)
    result = dict(samples=len(samples))
    for field in ("process_tree_rss_mb", "device_memory_used_mb", "device_gpu_utilization_percent"):
        values = [row[field] for row in samples if field in row and math.isfinite(row[field])]
        result[field + "_peak"] = max(values) if values else None
    return result


def geometry_summary(evidence):
    available = [row for row in evidence if row["status"] == "available"]
    return dict(target_frames=len(evidence), available=len(available), unavailable=len(evidence)-len(available),
        accepted_branches=dict(Counter(row["branch"] for row in available)),
        unavailable_reasons=dict(Counter(row["reason"] for row in evidence if row["status"] == "unavailable")),
        unavailable_branches=dict(Counter(row["branch"] for row in evidence if row["status"] == "unavailable")),
        available_descriptive_plane_bounds=dict(Counter(
            "inside_or_boundary" if row["ball_relative"]["inside_table_plane_bounds"] else "outside"
            for row in available)))


def summarize(run_root, output, expected_decoder="cpu"):
    run_root = Path(run_root).resolve()
    packet = read(PACKET / "receipt.json")
    assert sha(BUNDLE / "PAYLOAD_MANIFEST.json") == packet["payload_manifest_sha256"]
    assert sha(BUNDLE / "data/full_runtime_plan.json") == packet["plan_sha256"]
    inventory = read(BUNDLE / "PAYLOAD_MANIFEST.json")
    for name in ("code/server_table_probe.py", "code/public_heads_batch.py", "data/native_index.json"):
        expected = next(row["sha256"] for row in inventory["files"] if row["path"] == name)
        assert sha(BUNDLE / name) == expected
    plan, index = read(BUNDLE / "data/full_runtime_plan.json"), read(BUNDLE / "data/native_index.json")
    batch, commands = read(run_root / "batch_receipt.json"), read(run_root / "plan.json")["commands"]
    assert batch["completed"] and batch["exit_code"] == 0 and batch["model_runs_started"] == 2
    assert batch["training_runs"] == batch["scoring_runs"] == 0 and not batch["GT_read"]
    if expected_decoder == "cpu":
        assert batch["decoder"] == "cpu" and batch["detector_backend"] == "tensorrt_cached"
        assert batch["decoder_change"]["frozen_payload_sha256"] == packet["payload_manifest_sha256"]
        assert batch["decoder_change"]["source_sha256"] == sha(EXP / "code/server_table_probe_cpu.py")
    assert [arm["arm"] for arm in batch["arms"]] == list(ARMS)
    assert read(run_root / "run_status.json") == batch
    assert (run_root / "exit_code.txt").read_text(encoding="ascii").strip() == "0"
    paths = [Path(__file__), PACKET / "receipt.json", BUNDLE / "PAYLOAD_MANIFEST.json",
             BUNDLE / "data/full_runtime_plan.json", BUNDLE / "data/native_index.json",
             BUNDLE / "code/server_table_probe.py", BUNDLE / "code/public_heads_batch.py",
             run_root / "batch_receipt.json", run_root / "run_status.json", run_root / "plan.json",
             EXP / "analysis/probe_scope_v001.json", OLD_MANIFEST, FEATURES]
    if expected_decoder == "cpu":
        paths.append(EXP / "code/server_table_probe_cpu.py")
    predictions, arms, decisions = {}, {}, {}
    for arm, batch_arm in zip(ARMS, batch["arms"]):
        folder = run_root / arm
        receipt, status = read(folder / "arm_receipt.json"), read(folder / "run_status.json")
        assert receipt == batch_arm and receipt["completed"] and receipt["exit_code"] == 0
        assert receipt["stop_reason"] is None
        if expected_decoder == "cpu":
            assert receipt["decoder"] == "cpu"
        assert (folder / "console.exit_code.txt").read_text(encoding="ascii").strip() == "0"
        assert sha(folder / "predictions.jsonl") == receipt["predictions_sha256"]
        assert sha(folder / "run_status.json") == receipt["run_status_sha256"]
        assert commands[arm][commands[arm].index("--solution")+1] == ARMS[arm]
        assert commands[arm][commands[arm].index("--decoder")+1] == expected_decoder
        validate_arm(status, index)
        assert validate_decisions(folder, index, plan, arm) == receipt["decision_validation"]
        assert receipt["timing"] == status["timing"] and receipt["performance"] == status["performance"]
        resources = resource_peaks(folder / "resource_samples.jsonl")
        for key, value in resources.items():
            assert value == receipt["resource_observed_peaks"][key]
        predictions[arm] = lines(folder / "predictions.jsonl")
        decisions[arm] = {vid: read(folder / RECEIPTS[arm] / (vid + ".json")) for vid in IDS}
        arms[arm] = dict(predictions=len(predictions[arm]), complete_videos=10, complete_frames=3080,
            actual_decoder=expected_decoder, model_backend=status["solution_info"]["backend"],
            official_timing=status["timing"], official_performance=status["performance"],
            process_wall_seconds=receipt["process_wall_seconds"],
            prepare_inclusive_fps_from_rounded_total=3080/status["timing"]["total_sec"],
            resources=resources, resource_scope=receipt["resource_observed_peaks"]["scope"],
            event_decision_seconds=sum(row["event_decision_seconds"] for row in decisions[arm].values()),
            native_pts_index_seconds=sum(row["native_clock"]["pts_index_seconds"] for row in decisions[arm].values()))
        paths.extend(folder / name for name in ("arm_receipt.json", "run_status.json", "predictions.jsonl",
                                               "resource_samples.jsonl", "runtime_threads.json", "console.exit_code.txt"))
        paths.extend(folder / RECEIPTS[arm] / (vid + ".json") for vid in IDS)
    base_signature, probe_signature = (signature(predictions[arm]) for arm in ARMS)
    equivalence = dict(final_frame_xy_and_order_exact=base_signature == probe_signature,
        baseline_rows=len(base_signature), probe_rows=len(probe_signature),
        compared_fields=["video_id", "frame_id", "x", "y"],
        per_video={vid: [r for r in base_signature if r["video_id"] == vid] ==
                   [r for r in probe_signature if r["video_id"] == vid] for vid in IDS},
        native_pts="Verified against the packet native index in actual probe receipts; official predictions do not contain PTS")
    assert equivalence["final_frame_xy_and_order_exact"] == batch["output_equivalence"]["final_frame_xy_and_order_exact"]

    manifest = read(OLD_MANIFEST)
    evidence_root = Path(manifest["evidence_root"])
    spec = importlib.util.spec_from_file_location("table_probe_saved_spatial_features", FEATURES)
    feature = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(feature)
    families = {row["video_id"]: row["camera_family"] for row in read(EXP / "analysis/probe_scope_v001.json")["per_video"]}
    per_video, all_evidence = [], []
    costs, transitions, comparison_exclusions = Counter(), Counter(), Counter()
    matching_xy, total_comparable = 0, 0
    for clip in index["clips"]:
        vid = clip["video_id"]
        current = decisions["CURRENT_FRAME_TABLE"][vid]
        evidence = current["table_evidence"]
        all_evidence.extend(evidence)
        for group in ("capture_timing_seconds", "table_timing_seconds"):
            for key, value in current[group].items():
                costs[group + "." + key] += value
        old_path = evidence_root / "videos" / vid / "evidence.json"
        assert sha(old_path) == manifest["evidence_sha256"][str(old_path.relative_to(evidence_root))]
        paths.append(old_path)
        old = read(old_path)
        assert old["video_id"] == vid and old["meta"]["media_sha256"] == clip["media_sha256"]
        assert (old["meta"]["width"], old["meta"]["height"]) == (clip["width"], clip["height"])
        spatial = feature.SpatialEvidence(old)
        per_transitions, excluded = Counter(), Counter()
        equal_xy = 0
        for row in evidence:
            frame = row["native_frame"]
            window = spatial.windows.get(f"{vid}:{frame}")
            if window is None:
                excluded["old_frame_not_collected"] += 1
                continue
            if window["center_frame_id"] != frame or abs(window["center_pts_seconds"] - row["native_pts_seconds"]) > 1e-9:
                excluded["old_native_frame_or_pts_differ"] += 1
                continue
            equal_xy += window["center_xy"] == row["ball_xy"]
            old_available = False
            registration = spatial.registrations.get(frame)
            if spatial.reference_available and registration is not None and registration["status"] == "accepted":
                assert abs(registration["pts_seconds"] - row["native_pts_seconds"]) <= 1e-9
                xy = feature._project(feature._matrix(registration["H_source_to_reference"]), row["ball_xy"])
                old_available = xy is not None and feature._project(spatial.inverse_plane, xy) is not None
            new_available = row["status"] == "available"
            per_transitions[f"old_{'available' if old_available else 'unavailable'}_to_current_{'available' if new_available else 'unavailable'}"] += 1
        transitions.update(per_transitions)
        comparison_exclusions.update(excluded)
        total_comparable += sum(per_transitions.values())
        matching_xy += equal_xy
        parent = decisions["DENSE_UNION"][vid]
        per_video.append(dict(video_id=vid, camera_family=families[vid], native_frames=clip["frame_count"],
            original_dense_events=parent["dense_selected_events"], original_window_events=parent["window_selected_events"],
            probe_dense_events=current["dense_selected_events"], probe_window_events=current["window_selected_events"],
            final_events=current["selected_events"], outputs_exact=equivalence["per_video"][vid],
            geometry=geometry_summary(evidence), table_model_batches=current["table_model_calls"],
            cache=dict(cached_frames=current["capture"]["cached_frames"],
                peak_cached_bytes=current["capture"]["peak_cached_bytes"],
                peak_owned_image_bytes=current["capture"]["peak_owned_image_bytes"]),
            capture_timing_seconds=current["capture_timing_seconds"], table_timing_seconds=current["table_timing_seconds"],
            control_video_wall_seconds=parent["video_wall_seconds"], probe_video_wall_seconds=current["video_wall_seconds"],
            old_reference_available=spatial.reference_available,
            old_reference_branch=spatial.reference["branch"] if spatial.reference_available else None,
            old_current_same_frame_availability=dict(per_transitions), comparison_excluded=dict(excluded),
            old_ball_xy_exact_on_comparable_frames=equal_xy))
    base, probe = arms["DENSE_UNION"], arms["CURRENT_FRAME_TABLE"]
    costs["known_added_capture_and_collection_seconds"] = (
        costs["capture_timing_seconds.resize"] + costs["capture_timing_seconds.copy"] +
        costs["table_timing_seconds.collection_total"])
    delta = dict(
        official_timing_seconds={key: probe["official_timing"][key] - base["official_timing"][key]
                                 for key in ("prepare_sec", "infer_sec", "total_sec")},
        official_infer_fps=probe["official_performance"]["infer_fps"]-base["official_performance"]["infer_fps"],
        process_wall_seconds=probe["process_wall_seconds"]-base["process_wall_seconds"],
        inference_time_ratio=probe["official_timing"]["infer_sec"]/base["official_timing"]["infer_sec"])
    report = dict(completed=True, generated_utc=datetime.now(timezone.utc).isoformat(),
        run_root=str(run_root.relative_to(ROOT)), packet_archive_sha256=packet["archive_sha256"],
        actual_decoder=expected_decoder, original_packet_decoder=plan["decoder"],
        decoder_change=batch.get("decoder_change"),
        timing_scope=("Official runner with explicit CPU decoding and unchanged GPU/TensorRT inference; same-batch two-arm cost only"
                      if expected_decoder == "cpu" else "Official runner with explicit GPU decoding; same-batch two-arm cost only"),
        standard_gpu_decoder_competition_fps=None,
        prior_gpu_failure=dict(path="experiments/20261105_current_frame_table/runs/server_table_probe_v001/collection_20261105T112352158557Z/extracted/runs/probe10_v001",
            included_in_metrics=False, read_for_this_summary=False,
            note="Parent-confirmed separate failed GPU-decoding batch; its partial videos and times are not merged into this completed pair"),
        batch_wall_seconds=batch["batch_wall_seconds"], output_equivalence=equivalence, arms=arms,
        added_cost=delta, probe_phase_seconds=dict(costs),
        phase_accounting="collection_total already includes model prepare/transfer, forward, CPU decode and geometry; do not add both total and its subparts. Capture copy/resize is outside collection_total. Official inference includes full lifecycle and receipt I/O",
        geometry=geometry_summary(all_evidence),
        actual_table_batches=sum(row["table_model_batches"] for row in per_video),
        videos_with_current_geometry=sum(row["geometry"]["available"] > 0 for row in per_video),
        max_video_cache_bytes=max(row["cache"]["peak_cached_bytes"] for row in per_video),
        max_owned_image_bytes=max(row["cache"]["peak_owned_image_bytes"] for row in per_video),
        per_video_and_source=per_video,
        same_frame_historical_comparison=dict(comparable_frames=total_comparable,
            transitions=dict(transitions), exclusions=dict(comparison_exclusions),
            old_ball_xy_exact_on_comparable_frames=matching_xy,
            projection_definition="Evaluate saved old reference/registration geometry at the actual current ballXY on the same media, native frame and PTS; no oldframe interpolation or OOF140 target matching",
            limitation="Old reference+registration and current-frame table detection are different evidence methods; supported projection is not visual or physical accuracy"),
        table_asset_sha256=plan["table_asset"]["sha256"], head_assets=plan["head_assets"],
        sources={str(path.resolve().relative_to(ROOT)).replace("\\", "/"): sha(path) for path in paths},
        GT_read=False, scoring_runs=0, training_runs=0, model_calls=0, new_image_decodes=0,
        new_registration_calls=0, public15_used=False, protected33_used=False, ssh=False,
        limitations=["Fixed10 exposed development runtime/coverage probe; no event accuracy or generalization ranking",
                     "CPU-decoder throughput is not standard GPU-decoder competitionFPS and is not directly compared with historical64.6FPS",
                     "Each arm ran once in fixed order; timing and sampled peaks do not establish repeatability",
                     "No-event changes support output preservation, not a new precision gain",
                     "Geometry failures remain unknown evidence, never background labels; outside rays do not prove false positives",
                     "Table availability gains/losses use actual same-frame support only; historicalOOF140 count is not an execution gate"])
    save(output / "report.json", report)
    save(EXP / "analysis/table_probe_result_v001.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--decoder", choices=("cpu", "gpu"), default="cpu")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), argv=sys.argv, completed=False, exit_code=1)
    try:
        report = summarize(args.run_root, args.output, args.decoder)
        state.update(completed=True, exit_code=0)
        import json
        print(json.dumps({"arms": report["arms"], "geometry": report["geometry"],
                          "same_frame_comparison": report["same_frame_historical_comparison"]}, ensure_ascii=False))
    except BaseException:
        state["error"] = traceback.format_exc()
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(args.output / "run_status.json", state)
        (args.output / "exit_code.txt").write_text(str(state["exit_code"]), encoding="ascii")


if __name__ == "__main__":
    main()
