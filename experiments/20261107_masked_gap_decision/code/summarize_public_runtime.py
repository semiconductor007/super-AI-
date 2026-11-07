"""Validate a completed two-arm batch, then call the frozen public scorer once per arm."""
from __future__ import annotations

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
PUBLIC_GT = ROOT / "participant/pingpang/public_data/gt_public.jsonl"
sys.path.insert(0, str(BUNDLE / "code"))
from public_heads_batch import exact, save, sha
from server_gap_batch import ARMS, validate_decisions


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def summarize(run_root, output, state):
    packet = read(BUNDLE.parent / "receipt.json")
    exact(BUNDLE / "PAYLOAD_MANIFEST.json", packet["payload_manifest_sha256"])
    exact(BUNDLE / "data/full_runtime_plan.json", packet["plan_sha256"])
    inventory = read(BUNDLE / "PAYLOAD_MANIFEST.json")
    for row in inventory["files"]:
        if row["path"].startswith("code/"):
            exact(BUNDLE / row["path"], row["sha256"])
    plan, index = read(BUNDLE / "data/full_runtime_plan.json"), read(BUNDLE / "data/native_index.json")
    check(plan["arms"] == ARMS and plan["arm_order"] == list(ARMS) and plan["model_runs"] == 2,
          "Fixed two-arm plan differs")
    exact(HELPER, HELPER_SHA)
    spec = importlib.util.spec_from_file_location("masked_gap_public_checks", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    scorer = helper.import_scorer()
    manifest = BUNDLE / "input/manifest.json"
    exact(manifest, helper.MANIFEST_SHA)
    exact(PUBLIC_GT, helper.GT_SHA)
    by_id = helper.check_manifest(read(manifest))
    batch = read(run_root / "batch_receipt.json")
    check(batch["completed"] and batch["exit_code"] == 0 and batch["model_runs_started"] == 2,
          "Two-arm batch is incomplete")
    check(batch["training_runs"] == batch["scoring_runs"] == 0 and batch["GT_read"] is False,
          "Server batch scope changed")
    check([r["arm"] for r in batch["arms"]] == list(ARMS), "Actual arm order differs")
    commands = read(run_root / "plan.json")["commands"]
    receipts, statuses, decision_costs, gap_rows = {}, {}, {}, []
    evidence = [Path(__file__), HELPER, helper.SCORER_PATH, manifest, PUBLIC_GT,
                BUNDLE / "PAYLOAD_MANIFEST.json", BUNDLE / "data/full_runtime_plan.json",
                BUNDLE / "code/server_gap_batch.py", BUNDLE / "code/server_dense_batch.py",
                BUNDLE / "code/public_heads_batch.py", run_root / "batch_receipt.json", run_root / "plan.json"]
    # Verify both completions and all recorded prediction/decision identities
    # before either scoring call. This does not alter matching or coordinate GT.
    for arm, batch_arm in zip(ARMS, batch["arms"]):
        folder = run_root / arm
        receipt, status = read(folder / "arm_receipt.json"), read(folder / "run_status.json")
        check(receipt == batch_arm and receipt["completed"] and receipt["exit_code"] == 0
              and receipt["stop_reason"] is None, arm + " completion receipt differs")
        check((folder / "console.exit_code.txt").read_text(encoding="ascii").strip() == "0", arm + " child exit differs")
        exact(folder / "predictions.jsonl", receipt["predictions_sha256"])
        exact(folder / "run_status.json", receipt["run_status_sha256"])
        check(commands[arm][commands[arm].index("--solution") + 1] == ARMS[arm], arm + " entrypoint differs")
        predictions = scorer.load_events(folder / "predictions.jsonl", by_id)
        helper.check_status(status, by_id, predictions)
        check(receipt["timing"] == status["timing"] and receipt["performance"] == status["performance"],
              arm + " status timing differs")
        check(helper.finite(receipt["process_wall_seconds"], positive=True)
              and receipt["process_wall_seconds"] + .101 >= status["timing"]["total_sec"], arm + " invalid process timing")
        check(validate_decisions(folder, index, plan, arm) == receipt["decision_validation"], arm + " decisions differ")
        parent_paths = sorted((folder / "dense_context_union").glob("*.json"))
        parent_rows = [read(path) for path in parent_paths]
        decision_costs[arm] = dict(videos=len(parent_rows),
            original_2d_decision_seconds_sum=sum(r["event_decision_seconds"] for r in parent_rows),
            native_pts_index_seconds_sum=sum(r["native_clock"]["pts_index_seconds"] for r in parent_rows))
        evidence.extend(parent_paths)
        if arm == "MASKED_GAP":
            gap_paths = sorted((folder / "masked_gap_v001").glob("*.json"))
            gap_rows = [read(path) for path in gap_paths]
            evidence.extend(gap_paths)
        receipts[arm], statuses[arm] = receipt, status
        evidence.extend(folder / name for name in ("arm_receipt.json", "run_status.json", "predictions.jsonl",
            "console.exit_code.txt", "console.process.json", "resource_samples.jsonl"))
    before = {str(p.resolve()): sha(p) for p in evidence}
    results = {}
    for arm in ARMS:
        state["scoring_runs"] += 1
        save(output / "run_status.json", state)
        folder = run_root / arm
        result = scorer.evaluate(manifest, PUBLIC_GT, folder / "predictions.jsonl", folder / "run_status.json")
        check(result["performance"]["complete_run_verified"], arm + " scorer did not verify completion")
        save(output / (arm + "_public_score.json"), result)
        results[arm] = result
    check(before == {str(p.resolve()): sha(p) for p in evidence}, "Input evidence changed during scoring")
    gap_summary = dict(videos=len(gap_rows),
        diagnostic_source_gaps=sum(len(r["source_pts_gaps"]) for r in gap_rows),
        candidate_gaps=sum(r["proposal_counts"]["gaps"] for r in gap_rows),
        proposals=sum(len(r["proposals"]) for r in gap_rows),
        predicted_classes=dict(Counter(str(d["predicted_class"]) for r in gap_rows for d in r["decisions"])),
        admitted=sum(r["added_event_count"] for r in gap_rows),
        rejection_reasons=dict(Counter(d["reason"] for r in gap_rows for d in r["rejected"])),
        original_2d_events=sum(r["old_event_count"] for r in gap_rows),
        final_events=sum(r["new_event_count"] for r in gap_rows),
        timing_seconds_sum={key: sum(r["timing_seconds"][key] for r in gap_rows)
                            for key in ("proposal", "features", "classification", "admission", "gap_total", "base_decision", "wrapper_decision")},
        scope="Additional trajectory-only decision timing; official FPS includes the full pipeline and receipt writes",
        per_video=[{k: r[k] for k in ("video_id", "proposal_counts", "old_event_count", "added_event_count", "new_event_count", "timing_seconds")}
                   for r in gap_rows])
    summary = dict(completed=True, generated_utc=datetime.now(timezone.utc).isoformat(),
        arms={arm: dict(entrypoint=ARMS[arm], event_metrics=results[arm]["aggregate_event_metrics"],
            scores=results[arm]["scores"], per_angle=results[arm]["per_angle"], performance=results[arm]["performance"],
            official_timing=statuses[arm]["timing"], inference_fps=statuses[arm]["performance"]["infer_fps"],
            process_wall_seconds=receipts[arm]["process_wall_seconds"],
            matched_coordinate_and_frame_errors=helper.error_summary(results[arm]),
            artifacts=dict(predictions=str((run_root / arm / "predictions.jsonl").resolve()),
                run_status=str((run_root / arm / "run_status.json").resolve()),
                full_public_score_with_matches=str((output / (arm + "_public_score.json")).resolve()),
                original_2d_receipts=str((run_root / arm / "dense_context_union").resolve()),
                gap_receipts=str((run_root / arm / "masked_gap_v001").resolve()) if arm == "MASKED_GAP" else None)) for arm in ARMS},
        observed_delta_masked_minus_dense=dict(
            event_counts={key: results["MASKED_GAP"]["aggregate_event_metrics"][key] - results["DENSE_UNION"]["aggregate_event_metrics"][key]
                          for key in ("tp", "fp", "fn")},
            official_timing={key: statuses["MASKED_GAP"]["timing"][key] - statuses["DENSE_UNION"]["timing"][key]
                             for key in ("prepare_sec", "infer_sec", "total_sec")},
            inference_fps=statuses["MASKED_GAP"]["performance"]["infer_fps"] - statuses["DENSE_UNION"]["performance"]["infer_fps"]),
        decision_costs=decision_costs, masked_gap=gap_summary, evidence_sha256=before,
        scoring_runs=state["scoring_runs"], training_runs=0, model_runs=0, network_calls=0, protected33_used=False,
        limitations=["Exposed public15 local regression; not hidden score or independent generalization",
            "Frozen scorer matching, XY tolerance, ignore assumption and angle formulas unchanged",
            "Single fixed order; timing differences and detector cross-run variation are not repeatability evidence",
            "Within-arm preservation of original 2D events does not guarantee identical detector outputs between runs"])
    save(output / "report.json", summary)
    save(EXP / "analysis/public_runtime_result_v001.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                 completed=False, exit_code=1, scoring_runs=0, training_runs=0, model_runs=0, network_calls=0)
    try:
        report = summarize(args.run_root, args.output, state)
        state.update(completed=True, exit_code=0)
        print(json.dumps(dict(arms=report["arms"], masked_gap=report["masked_gap"]), ensure_ascii=False))
    except BaseException:
        state["error"] = traceback.format_exc()
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start)
        save(args.output / "run_status.json", state)
        (args.output / "exit_code.txt").write_text(str(state["exit_code"]), encoding="ascii")


if __name__ == "__main__":
    main()
