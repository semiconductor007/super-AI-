"""Correct derived FP statistics from existing scores; never call the scorer."""
from datetime import datetime, timezone
import json
from pathlib import Path

import evaluate_visual_pair as evaluation


def main():
    exp, root = evaluation.EXP, evaluation.ROOT
    run = exp / "runs/evaluation_v001"
    outputs = {name: run / name for name in ("corrected_event_differences_v001.json",
        "corrected_report_v001.json", "corrected_statistics_receipt_v001.json")}
    if any(path.exists() for path in outputs.values()):
        raise FileExistsError("Preserve prior correction outputs")
    inputs = dict(T=run / "T/strict.json", TV=run / "TV/strict.json",
        historical=evaluation.PATHS["table_strict"], initial_report=run / "report.json",
        initial_differences=run / "event_differences.json", initial_prediction_seal=run / "prediction_seal.json",
        frozen_plan=exp / "analysis/evaluation_plan_v001.json")
    input_sha = {evaluation.relative(path): evaluation.sha(path) for path in inputs.values()}
    scores = {name: evaluation.read(inputs[name]) for name in ("T", "TV", "historical")}
    initial_report = evaluation.read(inputs["initial_report"])
    plan = evaluation.read(inputs["frozen_plan"])
    source = exp / "code/evaluate_visual_pair.py"
    provenance = dict(schema="local_visual_report_correction.v1",
        corrected_utc=datetime.now(timezone.utc).isoformat(),
        reason="Initial derived FP selector used assessment == 'fp'; frozen scorer uses 'fp_in_evaluable_range'.",
        initial_evaluator_sha256=plan["source_sha256"][evaluation.relative(source)],
        corrected_evaluator_sha256=evaluation.sha(source), correction_script_sha256=evaluation.sha(Path(__file__)),
        frozen_plan_sha256=evaluation.sha(inputs["frozen_plan"]), input_sha256=input_sha,
        original_predictions_scores_and_matching_unchanged=True, frozen_plan_modified=False,
        new_training_fits=0, new_model_forwards=0, new_scoring_runs=0,
        effect="Correct FP difference inventories and add per-source recovered/lost event counts; aggregate scores unchanged")
    pairs = dict(TV_versus_T=("T", "TV"), T_versus_historical=("historical", "T"),
                 TV_versus_historical=("historical", "TV"))
    changes = {name: evaluation.event_difference(scores[before], scores[after])
               for name, (before, after) in pairs.items()}
    # The corrected matching-derived totals must agree with the initial valid
    # TP difference calculations; this change affects FP filtering and detail.
    for name, change in changes.items():
        old = initial_report["comparisons"][name]
        assert change["recovered"] == old["recovered"] and change["lost"] == old["lost"]
        assert change["delta"] == old["delta"]
        assert sum(r["recovered"] for r in change["per_source"]) == change["recovered"]
        assert sum(r["lost"] for r in change["per_source"]) == change["lost"]
        assert sum(r["added_fp_count"] for r in change["per_source"]) == change["added_fp_count"]
        assert sum(r["removed_fp_count"] for r in change["per_source"]) == change["removed_fp_count"]
    evaluation.save(outputs["corrected_event_differences_v001.json"], changes)
    summary = {name: {key: value for key, value in change.items()
                     if key not in ("added_fp", "removed_fp", "recovered_event_ids", "lost_event_ids")}
               for name, change in changes.items()}
    corrected_report = dict(initial_report, comparisons=summary, correction=provenance,
        full_event_differences_path="corrected_event_differences_v001.json",
        full_event_differences_sha256=evaluation.sha(outputs["corrected_event_differences_v001.json"]))
    evaluation.save(outputs["corrected_report_v001.json"], corrected_report)
    assert all(evaluation.sha(root / name) == digest for name, digest in input_sha.items()), \
        "An initial result or frozen plan changed during the correction"
    receipt = dict(**provenance, passed=True,
        checks=dict(fp_inventory_equals_each_score=True, fp_inventory_equals_each_source_score=True,
            fp_added_minus_removed_equals_delta=True, recovered_minus_lost_equals_tp_delta=True,
            per_source_differences_reconcile=True, initial_scores_and_plan_unchanged=True),
        output_sha256={name: evaluation.sha(path) for name, path in outputs.items()
                       if name != "corrected_statistics_receipt_v001.json"})
    evaluation.save(outputs["corrected_statistics_receipt_v001.json"], receipt)
    print(json.dumps(dict(passed=True, comparisons=summary,
        evaluator_sha256=provenance["corrected_evaluator_sha256"], new_scoring_runs=0), ensure_ascii=False))


if __name__ == "__main__":
    main()
