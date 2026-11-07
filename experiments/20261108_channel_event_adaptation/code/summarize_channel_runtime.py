"""Validate public15 ABBA and summarize using the unchanged public scorer."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
BUNDLE = EXP / "runs/packet_v001/bundle"
HELPER = ROOT / "experiments/20261103_public15_baseline/code/evaluate_public15.py"
HELPER_SHA = "7a3991bb1fd75a30d75090bf6d17752a16b08c2216e866116cbad4d2822802d7"
GT = ROOT / "participant/pingpang/public_data/gt_public.jsonl"
sys.path.insert(0, str(BUNDLE / "code"))
from public_heads_batch import exact, save, sha
from server_channel_batch import ARMS, validate_decisions


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def event_key(row):
    return row["video_id"], row["frame_id"], row["x"], row["y"]


def line_outcomes(score):
    outcomes, matched = {}, {}
    for video in score["per_video"]:
        vid = video["video_id"]
        for pair in video["matches"]:
            outcomes[pair["prediction_line"]] = "tp"
            matched[(vid, pair["gt_line"])] = dict(video_id=vid, **pair)
        for line in video["fp_prediction_lines"]:
            outcomes[line] = "fp"
        for line in video["ignored_prediction_lines"]:
            outcomes[line] = "ignored"
    return outcomes, matched


def event_difference(old_rows, new_rows, old_score, new_score):
    """Differences of exact outputs and already-scored matches; no new matching."""
    old, new = Counter(map(event_key, old_rows)), Counter(map(event_key, new_rows))
    removed, added = old-new, new-old
    old_outcomes, old_gt = line_outcomes(old_score)
    new_outcomes, new_gt = line_outcomes(new_score)
    def describe(rows, wanted, outcomes):
        remaining = Counter(wanted)
        result = []
        for line, row in enumerate(rows, 1):
            key = event_key(row)
            if remaining[key]:
                result.append(dict(row, prediction_line=line, frozen_scorer_outcome=outcomes[line]))
                remaining[key] -= 1
        return result
    added_rows = describe(new_rows, added, new_outcomes)
    removed_rows = describe(old_rows, removed, old_outcomes)
    by_frame = [{(r["video_id"], r["frame_id"]):r for r in rows} for rows in (old_rows, new_rows)]
    changed_xy = [dict(video_id=key[0], frame_id=key[1],
                      old_xy=[by_frame[0][key]["x"], by_frame[0][key]["y"]],
                      new_xy=[by_frame[1][key]["x"], by_frame[1][key]["y"]])
                  for key in sorted(by_frame[0].keys() & by_frame[1].keys())
                  if event_key(by_frame[0][key]) != event_key(by_frame[1][key])]
    return dict(exact_identity="video_id/frame_id/x/y, with multiplicity",
        common_exact_outputs=sum((old & new).values()), added_outputs=len(added_rows), removed_outputs=len(removed_rows),
        added_outcomes=dict(Counter(r["frozen_scorer_outcome"] for r in added_rows)),
        removed_outcomes=dict(Counter(r["frozen_scorer_outcome"] for r in removed_rows)),
        recovered_valid_gt=[new_gt[k] for k in sorted(new_gt.keys()-old_gt.keys())],
        lost_valid_gt=[old_gt[k] for k in sorted(old_gt.keys()-new_gt.keys())],
        common_matched_gt=len(old_gt.keys() & new_gt.keys()), same_frame_xy_changes=changed_xy,
        added_predictions=added_rows, removed_predictions=removed_rows,
        boundary="TP/FP/ignored and GT recovery come only from the fixed scorer. Output changes do not establish visual error causes; alternative maximum-cardinality matches may change matched GT identity.")


def stage_summary(folder, arm):
    if arm.startswith("CHANNEL_"):
        paths = sorted((folder / "channel_adaptation_v001").glob("*.json"))
        rows = [read(p) for p in paths]
        gap_keys = ("proposal", "features", "classification", "admission", "gap_total")
        stage = dict(videos=len(rows),
            event_decision_seconds_sum=sum(r["decision_seconds"] for r in rows),
            channel_selection_seconds_sum=sum(r["channel_selection_seconds"] for r in rows),
            gap_seconds_sum={k:sum(r["gap_timing_seconds"][k] for r in rows) for k in gap_keys},
            native_pts_index_seconds_sum=sum(r["native_clock"]["pts_index_seconds"] for r in rows),
            video_wall_seconds_sum=sum(r["video_wall_seconds"] for r in rows),
            original_precooldown_candidates=sum(r["original_precooldown_candidates"] for r in rows),
            full_candidates=sum(r["full_candidates"] for r in rows),
            dense_events=sum(r["dense_events"] for r in rows), window_events=sum(r["window_events"] for r in rows),
            gap_events_added=sum(r["gap_events_added"] for r in rows),
            original_candidates=sum(r["original_support"]["original_candidates"] for r in rows),
            added_dense_candidates=sum(len(r["original_support"]["added_candidate_frames"]) for r in rows),
            changed_original_centers=sum(len(r["original_support"]["changed_original_center_frames"]) for r in rows),
            replacement=dict(replaced=sum(r["replacement"]["replaced"] for r in rows),
                newly_detected_from_none=sum(c["old"] is None for r in rows for c in r["replacement"]["changes"]),
                reliable_originals_preserved=sum(r["replacement"]["reliable_originals_preserved"] for r in rows),
                unchanged_unreliable=sum(r["replacement"]["unchanged_unreliable"] for r in rows),
                selected_sources={str(c):sum(r["replacement"]["selected_sources"][str(c)] for r in rows) for c in (0,2)}),
            observation_support=dict(original_p1=True, original_windows=True, gap_observations="original"))
        per_video = [dict(video_id=r["video_id"], selected_events=r["selected_events"],
            replacements=r["replacement"]["replaced"], full_candidates=r["full_candidates"],
            decision_seconds=r["decision_seconds"], channel_selection_seconds=r["channel_selection_seconds"],
            gap_timing_seconds=r["gap_timing_seconds"], gap_events_added=r["gap_events_added"],
            native_pts_index_seconds=r["native_clock"]["pts_index_seconds"], video_wall_seconds=r["video_wall_seconds"]) for r in rows]
    else:
        base_paths = sorted((folder / "dense_context_union").glob("*.json"))
        gap_paths = sorted((folder / "masked_gap_v001").glob("*.json"))
        rows, gaps = [read(p) for p in base_paths], [read(p) for p in gap_paths]
        paths = base_paths + gap_paths
        keys = ("proposal", "features", "classification", "admission", "gap_total", "base_decision", "wrapper_decision")
        stage = dict(videos=len(rows),
            event_decision_seconds_sum=sum(r["event_decision_seconds"] for r in rows),
            channel_selection_seconds_sum=0.,
            gap_seconds_sum={k:sum(r["timing_seconds"][k] for r in gaps) for k in keys},
            native_pts_index_seconds_sum=sum(r["native_clock"]["pts_index_seconds"] for r in rows),
            video_wall_seconds_sum=sum(r["video_wall_seconds"] for r in rows),
            original_precooldown_candidates=sum(r["precooldown_candidates"] for r in rows),
            full_candidates=sum(r["full_candidates"] for r in rows),
            dense_events=sum(r["dense_selected_events"] for r in rows),
            window_events=sum(r["window_selected_events"] for r in rows),
            gap_events_added=sum(r["added_event_count"] for r in gaps),
            gap_proposals=sum(len(r["proposals"]) for r in gaps),
            original_candidates=sum(r["full_candidates"] for r in rows), added_dense_candidates=0,
            changed_original_centers=0, replacement=None)
        by_id = {r["video_id"]:r for r in gaps}
        per_video = [dict(video_id=r["video_id"], selected_events=r["selected_events"],
            full_candidates=r["full_candidates"], decision_seconds=r["event_decision_seconds"],
            channel_selection_seconds=0., gap_timing_seconds=by_id[r["video_id"]]["timing_seconds"],
            gap_events_added=by_id[r["video_id"]]["added_event_count"],
            native_pts_index_seconds=r["native_clock"]["pts_index_seconds"], video_wall_seconds=r["video_wall_seconds"]) for r in rows]
    return stage, per_video, paths


def summarize(run_root, output, state):
    packet = read(BUNDLE.parent / "receipt.json")
    exact(BUNDLE / "PAYLOAD_MANIFEST.json", packet["payload_manifest_sha256"])
    exact(BUNDLE / "data/full_runtime_plan.json", packet["plan_sha256"])
    for item in read(BUNDLE / "PAYLOAD_MANIFEST.json")["files"]:
        if item["path"].startswith("code/"):
            exact(BUNDLE / item["path"], item["sha256"])
    plan, index = read(BUNDLE / "data/full_runtime_plan.json"), read(BUNDLE / "data/native_index.json")
    require(plan["arms"] == ARMS and plan["arm_order"] == list(ARMS) and plan["model_runs"] == 4,
            "Frozen public15 ABBA scope differs")
    exact(HELPER, HELPER_SHA)
    spec = importlib.util.spec_from_file_location("channel_public_helper", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    scorer = helper.import_scorer()
    manifest = BUNDLE / "input/manifest.json"
    exact(manifest, helper.MANIFEST_SHA)
    exact(GT, helper.GT_SHA)
    manifest_doc = read(manifest)
    by_id = helper.check_manifest(manifest_doc)
    batch = read(run_root / "batch_receipt.json")
    require(batch["completed"] and batch["exit_code"] == 0 and batch["model_runs_started"] == 4
            and batch["training_runs"] == batch["scoring_runs"] == 0 and not batch["GT_read"], "Incomplete batch")
    require([r["arm"] for r in batch["arms"]] == list(ARMS), "Actual ABBA order differs")
    commands = read(run_root / "plan.json")["commands"]
    statuses, receipts, raw, stages, per_video_stages = {}, {}, {}, {}, {}
    evidence = [Path(__file__), HELPER, helper.SCORER_PATH, manifest, GT,
        BUNDLE / "PAYLOAD_MANIFEST.json", BUNDLE / "data/full_runtime_plan.json",
        run_root / "batch_receipt.json", run_root / "plan.json"]
    for arm, actual in zip(ARMS, batch["arms"]):
        folder = run_root / arm
        receipt, status = read(folder / "arm_receipt.json"), read(folder / "run_status.json")
        require(receipt == actual and receipt["completed"] and receipt["exit_code"] == 0
                and receipt["stop_reason"] is None, arm + " completion receipt differs")
        require((folder / "console.exit_code.txt").read_text().strip() == "0", arm + " process failed")
        exact(folder / "predictions.jsonl", receipt["predictions_sha256"])
        exact(folder / "run_status.json", receipt["run_status_sha256"])
        require(commands[arm][commands[arm].index("--solution")+1] == ARMS[arm], arm + " entrypoint differs")
        helper.check_status(status, by_id, scorer.load_events(folder / "predictions.jsonl", by_id))
        require(receipt["timing"] == status["timing"] and receipt["performance"] == status["performance"], "Timing mismatch")
        require(helper.finite(receipt["process_wall_seconds"], positive=True)
                and receipt["process_wall_seconds"] + .101 >= status["timing"]["total_sec"], "Process wall mismatch")
        require(validate_decisions(folder, index, plan, arm) == receipt["decision_validation"], "Decision receipt mismatch")
        stage, per_video, stage_paths = stage_summary(folder, arm)
        require(stage["videos"] == 15, "Stage receipt video coverage differs")
        statuses[arm], receipts[arm], raw[arm] = status, receipt, lines(folder / "predictions.jsonl")
        stages[arm], per_video_stages[arm] = stage, per_video
        evidence += stage_paths + [folder/name for name in ("arm_receipt.json", "run_status.json", "predictions.jsonl",
            "console.exit_code.txt", "console.process.json", "resource_samples.jsonl")]
    before = {str(p.resolve()):sha(p) for p in evidence}
    save(output / "input_seal.json", before)
    unique_scores, results, accuracy_sources = {}, {}, {}
    for arm in ARMS:
        digest = receipts[arm]["predictions_sha256"]
        if digest not in unique_scores:
            state["event_scoring_runs"] += 1
            save(output / "run_status.json", state)
            folder = run_root / arm
            result = scorer.evaluate(manifest, GT, folder / "predictions.jsonl", folder / "run_status.json")
            require(result["performance"]["complete_run_verified"], "Scorer completion gate failed")
            score_path = output / (arm + "_public_score.json")
            save(score_path, result)
            unique_scores[digest] = (result, arm, score_path)
        result, source_arm, score_path = unique_scores[digest]
        results[arm] = result
        accuracy_sources[arm] = dict(source_arm=source_arm, reused_byte_identical_output=source_arm != arm,
            score_path=str(score_path), score_sha256=sha(score_path), predictions_sha256=digest)
    arms = {}
    for arm in ARMS:
        status, receipt, accuracy = statuses[arm], receipts[arm], results[arm]
        runtime = scorer.runtime_report(status, manifest_doc["videos"], accuracy["aggregate_event_metrics"]["predictions"])
        require(runtime["total_score_eligible"] and runtime["complete_run_verified"], "Scorer timing gate failed")
        points = accuracy["scores"]["accuracy_out_of_75"]
        arms[arm] = dict(entrypoint=ARMS[arm], event_metrics=accuracy["aggregate_event_metrics"],
            per_angle=accuracy["per_angle"], matched_coordinate_and_frame_errors=helper.error_summary(accuracy),
            official_timing=status["timing"], inference_fps=status["performance"]["infer_fps"],
            including_prepare_fps=2109/status["timing"]["total_sec"],
            process_wall_seconds=receipt["process_wall_seconds"], process_wall_fps=2109/receipt["process_wall_seconds"],
            scores=dict(accuracy_out_of_75=points, performance_out_of_25=runtime["primary_performance_points"],
                total_out_of_100=points+runtime["primary_performance_points"],
                conservative_total_including_prepare=points+runtime["conservative_end_to_end_performance_points"]),
            performance=runtime, completeness=status["totals"], stage_sums=stages[arm],
            per_video_stages=per_video_stages[arm], resources=receipt["resource_observed_peaks"],
            accuracy_source=accuracy_sources[arm], predictions_path=str(run_root/arm/"predictions.jsonl"),
            run_status_path=str(run_root/arm/"run_status.json"))
    repeats = {name:dict(
        predictions_byte_equal=receipts[name+"_A"]["predictions_sha256"] == receipts[name+"_B"]["predictions_sha256"],
        event_identity_equal=Counter(map(event_key, raw[name+"_A"])) == Counter(map(event_key, raw[name+"_B"])),
        predictions_sha256={repeat:receipts[name+"_"+repeat]["predictions_sha256"] for repeat in ("A", "B")})
        for name in ("MASKED", "CHANNEL")}
    differences = {}
    for old, new in (("MASKED_A", "CHANNEL_A"), ("MASKED_B", "CHANNEL_B"),
                     ("MASKED_A", "MASKED_B"), ("CHANNEL_A", "CHANNEL_B")):
        differences[new+"_minus_"+old] = event_difference(raw[old], raw[new], results[old], results[new])
    save(output / "event_differences.json", differences)
    require(before == {str(p.resolve()):sha(p) for p in evidence}, "Evidence changed during summary")
    report = dict(schema="channel_adaptation_public15_runtime.v1", completed=True,
        generated_utc=datetime.now(timezone.utc).isoformat(), run_root=str(run_root), arm_order=list(ARMS), arms=arms,
        repeat_equivalence=repeats,
        pair_summary={name:dict(inference_fps=[arms[name+"_"+r]["inference_fps"] for r in ("A", "B")],
            inference_seconds=[arms[name+"_"+r]["official_timing"]["infer_sec"] for r in ("A", "B")],
            pooled_fps_from_rounded_seconds=4218/sum(arms[name+"_"+r]["official_timing"]["infer_sec"] for r in ("A", "B")),
            local_totals=[arms[name+"_"+r]["scores"]["total_out_of_100"] for r in ("A", "B")]) for name in ("MASKED", "CHANNEL")},
        observed_candidate_deltas={repeat:dict(
            event_counts={k:arms["CHANNEL_"+repeat]["event_metrics"][k]-arms["MASKED_"+repeat]["event_metrics"][k] for k in ("tp", "fp", "fn")},
            local_total=arms["CHANNEL_"+repeat]["scores"]["total_out_of_100"]-arms["MASKED_"+repeat]["scores"]["total_out_of_100"],
            inference_fps=arms["CHANNEL_"+repeat]["inference_fps"]-arms["MASKED_"+repeat]["inference_fps"])
            for repeat in ("A", "B")},
        event_difference_summary={name:{k:value[k] for k in ("common_exact_outputs", "added_outputs", "removed_outputs", "added_outcomes", "removed_outcomes", "common_matched_gt")}
            | dict(recovered_gt=len(value["recovered_valid_gt"]), lost_gt=len(value["lost_valid_gt"]), same_frame_xy_changes=len(value["same_frame_xy_changes"]))
            for name,value in differences.items()},
        event_differences=dict(path=str(output/"event_differences.json"), sha256=sha(output/"event_differences.json")),
        evidence_seal=dict(path=str(output/"input_seal.json"), sha256=sha(output/"input_seal.json")),
        event_scoring_runs=state["event_scoring_runs"], training_runs=0, model_runs=0, network_calls=0, protected33_used=False,
        limitations=["Exposed public15 regression; not hidden score or independent generalization. Frozen matching, XY/time tolerance and ignore assumption unchanged.",
            "Byte-identical repetitions share accuracy evaluation only; each arm gets its own fixed-scorer runtime report and performance points.",
            "Official infer FPS is primary. Prepare/process costs are separate, and two ABBA repetitions describe this batch only.",
            "Stage timers are diagnostic subsets: gap_total includes its component timers; baseline wrapper_decision includes base/gap, and PTS indexing can overlap. Do not sum nested/overlapping timers into wall time.",
            "RSS is process-tree sampled; GPU memory/utilization are device-wide one-second samples, not exact allocation maxima.",
            "More reliable-channel observations do not prove correct ball locations. Output/matching differences do not establish visual error causes."])
    save(output / "report.json", report)
    save(EXP / "analysis/public_runtime_result_v001.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, completed=False,
        exit_code=1, event_scoring_runs=0, training_runs=0, model_runs=0, network_calls=0)
    try:
        report = summarize(args.run_root.resolve(), args.output, state)
        state.update(completed=True, exit_code=0)
        print(json.dumps(dict(completed=True, arms={arm:{k:r[k] for k in
            ("event_metrics", "scores", "official_timing", "inference_fps", "resources")} for arm,r in report["arms"].items()},
            repeats=report["repeat_equivalence"], event_scoring_runs=report["event_scoring_runs"]), ensure_ascii=False))
    except BaseException:
        state["error"] = traceback.format_exc()
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(args.output / "run_status.json", state)
        (args.output / "exit_code.txt").write_text(str(state["exit_code"])+"\n", encoding="ascii")


if __name__ == "__main__":
    main()
