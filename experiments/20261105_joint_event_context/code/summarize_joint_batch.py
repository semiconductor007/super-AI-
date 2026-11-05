"""Score the completed three-arm batch with the existing frozen public scorer."""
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
PLAN = EXP / "analysis/public_comparison_plan_v001.json"
BUNDLE = EXP / "runs/packet_v001/bundle"
HELPER = ROOT / "experiments/20261103_public15_baseline/code/evaluate_public15.py"
sys.path.append(str(ROOT / "experiments/20261103_heads_runtime_and_3d/code"))
from public_heads_batch import sha, save
from server_joint_batch import ARMS, RECEIPTS, validate_decisions


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def summarize(run_root, output):
    plan, packet = read(PLAN), read(BUNDLE.parent / "receipt.json")
    assert plan["current_arms"] == list(ARMS) and plan["protected33_used"] is False
    assert sha(BUNDLE / "PAYLOAD_MANIFEST.json") == packet["payload_manifest_sha256"]
    assert sha(BUNDLE / "data/full_runtime_plan.json") == packet["plan_sha256"]
    assert sha(PLAN) == sha(BUNDLE / "data/public_comparison_plan.json")
    runtime_plan = read(BUNDLE / "data/full_runtime_plan.json")
    assert runtime_plan["arms"] == ARMS and runtime_plan["arm_order"] == list(ARMS)
    sources = {name: ROOT / row["path"] for name, row in plan["sources"].items()}
    for name, path in sources.items():
        assert sha(path) == plan["sources"][name]["sha256"], name
    spec = importlib.util.spec_from_file_location("union_public_scoring_checks", HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    scorer = helper.import_scorer()
    assert helper.SCORER_PATH.resolve() == sources["scorer"].resolve()
    by_id = helper.check_manifest(read(sources["manifest"]))
    batch = read(run_root / "batch_receipt.json")
    assert batch["completed"] and batch["exit_code"] == 0 and batch["model_runs_started"] == 3
    assert batch["training_runs"] == batch["scoring_runs"] == 0 and batch["GT_read"] is False
    assert [r["arm"] for r in batch["arms"]] == list(ARMS)
    index = read(BUNDLE / "data/native_index.json")
    commands = read(run_root / "plan.json")["commands"]
    receipts, statuses, decision_costs = {}, {}, {}
    evidence = [Path(__file__), PLAN, HELPER, BUNDLE / "PAYLOAD_MANIFEST.json",
        BUNDLE / "data/full_runtime_plan.json", BUNDLE / "data/public_comparison_plan.json",
        run_root / "batch_receipt.json", run_root / "plan.json", *sources.values()]
    # Check all three actual completions before making any scoring call.
    for arm, batch_arm in zip(ARMS, batch["arms"]):
        folder = run_root / arm
        receipt, status = read(folder / "arm_receipt.json"), read(folder / "run_status.json")
        assert receipt == batch_arm and receipt["completed"] and receipt["exit_code"] == 0 and receipt["stop_reason"] is None
        assert (folder / "console.exit_code.txt").read_text(encoding="ascii").strip() == "0"
        assert receipt["predictions_sha256"] == sha(folder / "predictions.jsonl")
        assert receipt["run_status_sha256"] == sha(folder / "run_status.json")
        assert commands[arm][commands[arm].index("--solution")+1] == ARMS[arm]
        predictions = scorer.load_events(folder / "predictions.jsonl", by_id)
        helper.check_status(status, by_id, predictions)
        assert receipt["timing"] == status["timing"] and receipt["performance"] == status["performance"]
        assert helper.finite(receipt["process_wall_seconds"], positive=True)
        assert receipt["process_wall_seconds"] + .101 >= status["timing"]["total_sec"]
        assert validate_decisions(folder, index, runtime_plan, arm) == receipt["decision_validation"]
        receipt_paths = sorted((folder / RECEIPTS[arm][0]).glob("*.json"))
        decisions = [read(path) for path in receipt_paths]
        decision_costs[arm] = dict(videos=len(decisions),
            event_decision_seconds_sum=sum(r["event_decision_seconds"] for r in decisions),
            native_pts_index_seconds_sum=sum(r["native_clock"]["pts_index_seconds"] for r in decisions),
            per_video=decisions, full_video_inference_fps_from_cache=None)
        receipts[arm], statuses[arm] = receipt, status
        evidence += receipt_paths + [folder / name for name in ("arm_receipt.json", "run_status.json",
            "predictions.jsonl", "console.exit_code.txt", "console.process.json", "resource_samples.jsonl")]
    historical = read(sources["historical_public_score"])
    assert {k: historical["pooled"][k] for k in ("tp", "fp", "fn")} == plan["reported_historical_counts"]
    results = {}
    for arm in ARMS:
        folder = run_root / arm
        result = scorer.evaluate(sources["manifest"], sources["public_gt"], folder / "predictions.jsonl", folder / "run_status.json")
        assert result["performance"]["complete_run_verified"]
        save(output / (arm + "_public_score.json"), result)
        results[arm] = result
    summary = dict(completed=True, generated_utc=datetime.now(timezone.utc).isoformat(),
        arms={arm: dict(event_metrics=results[arm]["aggregate_event_metrics"], scores=results[arm]["scores"],
            per_angle=results[arm]["per_angle"], performance=results[arm]["performance"],
            official_timing=statuses[arm]["timing"], process_wall_seconds=receipts[arm]["process_wall_seconds"]) for arm in ARMS},
        decision_costs=decision_costs,
        historical_reference=dict(event_metrics=plan["reported_historical_counts"],
            accuracy_out_of75=plan["reported_historical_accuracy_out_of75"], same_batch=False),
        sources={str(p.resolve().relative_to(ROOT)): sha(p) for p in evidence},
        scoring_runs=3, training_runs=0, model_runs=0, network_calls=0, protected33_used=False,
        limitations=["Exposed public15 local reproduction, not hidden score or independent validation",
            "Single fixed-order run per arm; no repeatability claim or automatic rerun",
            "Actual detector cross-run variation may affect outputs; historical static is only a capability reference"])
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
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, completed=False, exit_code=1)
    try:
        report = summarize(args.run_root, args.output)
        state.update(completed=True, exit_code=0)
        print(json.dumps(report["arms"], ensure_ascii=False))
    except BaseException:
        state["error"] = traceback.format_exc()
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(args.output / "run_status.json", state)
        (args.output / "exit_code.txt").write_text(str(state["exit_code"]), encoding="ascii")


if __name__ == "__main__":
    main()
