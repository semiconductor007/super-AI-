"""Summarize completed window OOF evidence without scoring or model execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261104_event_decision_rebuild/runs/lofo_v001/report.json"
ARMS = ("parent", "previous_complete_2d", "window_events")
TOLERANCES = ("strict", "tolerance40ms")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def artifact(path):
    return dict(path=str(path.resolve()), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def delta(after, before, keys=("tp", "fp", "fn", "f1")):
    return {key: after[key] - before[key] for key in keys}


def summarize(run):
    report = read(run / "report.json")
    status = read(run / "run_status.json")
    assert status["completed"] and status["exit_code"] == 0 and status["fits_completed"] == 10
    assert report["training_fits"] == 10 and not report["final_full121_fit"]
    assert not report["protected33_used"] and not report["public15_used"]
    evaluation, fits = report["evaluation"], report["fits"]
    assert evaluation["controls_metric_and_matching_exact"]
    arms = {name: {t: evaluation["arms"][name][t] for t in TOLERANCES} for name in ARMS}
    comparisons = {}
    for name in TOLERANCES:
        new = arms["window_events"][name]
        controls = {}
        for control in ("previous_complete_2d", "parent"):
            old = arms[control][name]
            old_groups = {r["camera_family"]: r for r in old["families"]}
            assert {r["camera_family"] for r in new["families"]} == set(old_groups)
            groups = [dict(camera_family=r["camera_family"],
                before={k: old_groups[r["camera_family"]][k] for k in ("tp", "fp", "fn", "f1")},
                after={k: r[k] for k in ("tp", "fp", "fn", "f1")},
                delta=delta(r, old_groups[r["camera_family"]])) for r in new["families"]]
            controls[control] = dict(aggregate_delta=delta(new["metrics"], old["metrics"]),
                source_macro_f1_delta=new["source_macro_f1"] - old["source_macro_f1"],
                source_groups=groups,
                source_f1_changes=dict(improved=sum(r["delta"]["f1"] > 0 for r in groups),
                    unchanged=sum(r["delta"]["f1"] == 0 for r in groups),
                    declined=sum(r["delta"]["f1"] < 0 for r in groups)))
        comparisons[name] = controls
    changes_path = run / "evaluation/matched_event_changes.json"
    changes = read(changes_path)
    assert {k: len(v) for k, v in changes.items()} == evaluation["matched_event_changes"]
    coverage = evaluation["supervision_coverage_recall"]
    assert coverage["window_events"]["strict"]["without_legal_positive_window"]["total_events"] == 133
    assert all(f["epochs"] == 80 for f in fits)
    previous = read(PREVIOUS)
    old_fits = previous["fits"]
    costs = dict(actual_process_wall_seconds=status["wall_seconds"],
        fit_seconds_total=sum(f["fit_seconds"] for f in fits),
        fit_seconds_per_fold=[dict(fold_id=f["fold_id"], held_out_family=f["held_out_family"],
            fit_seconds=f["fit_seconds"], optimizer_steps=f["optimizer_steps"],
            parameters=f["parameters"]) for f in fits],
        optimizer_steps_total=sum(f["optimizer_steps"] for f in fits),
        parameters=sorted({f["parameters"] for f in fits}),
        held_out_encode_seconds_total=sum(f["held_out_encode_seconds"] for f in fits),
        held_out_location_seconds_total=sum(f["held_out_location_seconds"] for f in fits),
        held_out_presence_seconds_total=sum(f["held_out_presence_seconds"] for f in fits),
        held_out_model_seconds_total=sum(f["held_out_model_seconds"] for f in fits),
        selection_seconds=evaluation["selection_seconds"],
        previous_complete2d=dict(parameters=sorted({f["parameters"] for f in old_fits}),
            fit_seconds_total=sum(f["fit_seconds"] for f in old_fits),
            held_out_model_seconds_total=sum(f["held_out_model_seconds"] for f in old_fits)),
        scope="Measured local CPU OOF fit/encode/presence/location/selection; prior cost is a different run, not a controlled speed benchmark",
        full_video_inference_fps=None)
    input_paths = [Path(__file__), PREVIOUS, run / "report.json", run / "run_status.json",
        run / "source_seal.json", run / "training_plan.json", changes_path,
        run / "evaluation/supervision_coverage_recall.json", run / "evaluation/decoding_cost.json",
        run / "oof_presence_probabilities.npy", run / "oof_location_logits.npy",
        run / "evaluation/window_events/predictions.json"]
    return dict(completed=True, generated_at_utc=datetime.now(timezone.utc).isoformat(),
        scope="Source-held-out development121 provisional timeline evaluation; exposed development and not independent confirmation",
        display_names=dict(parent="Fixed P1", previous_complete_2d="Previous complete2D", window_events="Window presence/location"),
        videos=121, table_events=680, candidates=8466, windows=8466,
        arms=arms, new_window_minus_controls=comparisons,
        recovered_lost_vs_previous_complete2d=dict(counts=evaluation["matched_event_changes"], source=artifact(changes_path)),
        supervision_coverage_recall=coverage, zero_candidate_video_ids=evaluation["zero_candidate_video_ids"],
        costs=costs, model_assets=[dict(fold_id=f["fold_id"], model_sha256=f["model_sha256"],
            normalization_sha256=f["normalization_sha256"], membership_sha256=f["membership_sha256"],
            normalization_membership_sha256=f["normalization_membership_sha256"]) for f in fits],
        evaluator_sha256=evaluation["evaluator_sha256"], timeline_sha256=evaluation["timeline_sha256"],
        protocol_sha256=report["protocol_sha256"], dataset_manifest_sha256=report["dataset_manifest_sha256"],
        input_sources=[artifact(p) for p in input_paths],
        original_training_fits=10, original_epochs_per_fit=80, summary_training_fits=0,
        summary_model_runs=0, summary_scoring_runs=0, network_calls=0, public15_used=False, protected33_used=False,
        limitations=["All680 table events remain in evaluation; absence of legal positive windows is reported rather than excluded",
            "Strict and40ms metrics are separate; no frame-to-ms conversion from fixed25FPS",
            "Selection uses presence only for event confidence; location logits select a real native candidate",
            "Research continuation and stable reference replacement are distinct decisions; no automatic tiny-macro veto",
            "No public or hidden accuracy/score or complete inference FPS is inferred from cached OOF cost"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=EXP / "runs/lofo_v001")
    parser.add_argument("--output", type=Path, default=EXP / "analysis/comparison_v001.json")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Preserve previous summary; use a new output path")
    result = summarize(args.run_root.resolve())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(output=str(args.output),
        strict={a: r["strict"]["metrics"] for a, r in result["arms"].items()},
        source_macro={a: r["strict"]["source_macro_f1"] for a, r in result["arms"].items()},
        recovered_lost=result["recovered_lost_vs_previous_complete2d"]["counts"])), flush=True)


if __name__ == "__main__":
    main()
