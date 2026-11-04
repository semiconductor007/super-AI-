"""One frozen late union of two existing complete2D OOF event outputs.

No model execution, training, new proposals or threshold search. Cross-model
raw log-margin ranking is a fixed heuristic, not calibrated probability fusion.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL = EXP / "analysis/combination_protocol_v001.json"
PREVIOUS = ROOT / "experiments/20261104_event_decision_rebuild"
SELECTOR = PREVIOUS / "versions/v001/participant/pingpang/participant/event_decision_v001/selection.py"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
TIMELINE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def compact(result):
    families = result["per_camera_family"]
    return dict(metrics=result["metrics_on_evaluable_regions"], families=families,
        source_macro_f1=sum(f["f1"] for f in families) / len(families),
        total_predictions=result["total_predictions"],
        excluded=result["unknown_excluded_predictions"] + result["partial_positive_excluded_predictions"])


def reward(row):
    p = row["probabilities"]
    assert len(p) == 3 and all(math.isfinite(v) and 0 <= v <= 1 for v in p)
    assert abs(sum(p) - 1) < 1e-5 and p[0] > max(p[1:])
    return math.log(max(p[0], 1e-30)) - math.log(max(p[1], p[2], 1e-30))


def key(row):
    return row["clip_id"], row["native_frame_id"]


def compare(after, before):
    a, b = compact(after), compact(before)
    old_groups = {r["camera_family"]: r for r in b["families"]}
    missed_new, missed_old = set(after["missed_event_ids"]), set(before["missed_event_ids"])
    recovered, lost = sorted(missed_old - missed_new), sorted(missed_new - missed_old)
    return dict(aggregate_delta={k: a["metrics"][k] - b["metrics"][k] for k in ("tp", "fp", "fn", "f1")},
        source_macro_f1_delta=a["source_macro_f1"] - b["source_macro_f1"],
        recovered_events=len(recovered), lost_events=len(lost), recovered_event_ids=recovered, lost_event_ids=lost,
        fp_cost_net=a["metrics"]["fp"] - b["metrics"]["fp"],
        sources=[dict(camera_family=r["camera_family"],
            before={k: old_groups[r["camera_family"]][k] for k in ("tp", "fp", "fn", "f1")},
            after={k: r[k] for k in ("tp", "fp", "fn", "f1")},
            delta={k: r[k] - old_groups[r["camera_family"]][k] for k in ("tp", "fp", "fn", "f1")})
            for r in a["families"]])


def execute(out):
    protocol = read(PROTOCOL)
    assert protocol["planned_variants"] == 1 and protocol["model_runs"] == protocol["training_runs"] == 0
    inputs, sources = {}, [Path(__file__), PROTOCOL, SELECTOR, SCORER, TIMELINE]
    for name in ("old", "window"):
        path = ROOT / protocol["inputs"][name]["path"]
        assert sha(path) == protocol["inputs"][name]["sha256"]
        inputs[name] = read(path)
        assert len(inputs[name]) == len({key(r) for r in inputs[name]})
        sources.append(path)
    window_report_path = EXP / "runs/lofo_v001/report.json"
    window_report = read(window_report_path)
    assert sha(SCORER) == window_report["evaluation"]["evaluator_sha256"]
    assert sha(TIMELINE) == window_report["evaluation"]["timeline_sha256"]
    sources.append(window_report_path)
    timeline = read(TIMELINE)
    allowed_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(read(allowed_path)["video_ids"])
    assert len(allowed) == 121 and {r["clip_id"] for r in timeline["clips"]} == allowed
    assert all(r["clip_id"] in allowed for rows in inputs.values() for r in rows)
    sources.append(allowed_path)
    selector, scorer = module("complete_union_selector", SELECTOR), module("complete_union_scorer", SCORER)
    save(out / "effective_protocol.json", protocol)
    started = time.perf_counter()
    by_key = defaultdict(dict)
    for origin, rows in inputs.items():
        for row in rows:
            by_key[key(row)][origin] = row
    winners, decisions, geometry_differences = {}, [], []
    for identity, choices in sorted(by_key.items()):
        margins = {name: reward(row) for name, row in choices.items()}
        winner = max(choices, key=lambda name: (margins[name], name == "window"))
        winners[identity] = dict(event=choices[winner], selected_model=winner,
            available_models=sorted(choices), raw_log_margin=margins[winner])
        if len(choices) == 2:
            old, window = choices["old"], choices["window"]
            differences = {k: dict(old=old[k], window=window[k], delta=window[k] - old[k])
                for k in ("x", "y", "pts_seconds") if old[k] != window[k]}
            if differences:
                geometry_differences.append(dict(clip_id=identity[0], frame_id=identity[1],
                    differences=differences, chosen_model=winner, coordinates_averaged=False))
            decisions.append(dict(clip_id=identity[0], frame_id=identity[1],
                selected_model=winner, raw_log_margins=margins, exact_tie=margins["old"] == margins["window"]))
    by_video = defaultdict(list)
    for identity, winner in winners.items():
        row = winner["event"]
        by_video[identity[0]].append(dict(native_frame=identity[1], native_pts_seconds=row["pts_seconds"],
            center_observation=dict(x=row["x"], y=row["y"]), candidate_id=row["candidate_id"],
            sources=row["sources"]))
    predictions, per_video = [], []
    for video_id in sorted(allowed):
        rows = by_video[video_id]
        probabilities = [winners[(video_id, r["native_frame"])]["event"]["probabilities"] for r in rows]
        selected = selector.select_events(rows, probabilities, minimum_separation_seconds=.08)
        for event in selected:
            winner = winners[(video_id, event["frame_id"])]
            predictions.append(dict(clip_id=video_id, native_frame_id=event["frame_id"], **event,
                selected_model=winner["selected_model"], available_models=winner["available_models"]))
        per_video.append(dict(video_id=video_id, union_candidates=len(rows), selected=len(selected)))
    selection_seconds = time.perf_counter() - started
    save(out / "predictions.json", predictions)
    save(out / "same_frame_decisions.json", decisions)
    save(out / "same_frame_geometry_differences.json", geometry_differences)
    controls = dict(old=PREVIOUS / "runs/lofo_v001/evaluation/full_pool",
                    window=EXP / "runs/lofo_v001/evaluation/window_events")
    scores, comparisons = {}, {}
    for label, tolerance in (("strict", 0.), ("tolerance40ms", .04)):
        result = scorer.evaluate(timeline, predictions, tolerance)
        assert result["metrics_on_evaluable_regions"]["tp"] + result["metrics_on_evaluable_regions"]["fn"] == 680
        save(out / (label + ".json"), result)
        scores[label], comparisons[label] = dict(union=compact(result)), {}
        for name, directory in controls.items():
            path = directory / (label + ".json")
            before = read(path)
            sources.append(path)
            scores[label][name] = compact(before)
            comparisons[label][name] = compare(result, before)
    save(out / "matched_and_source_changes.json", comparisons)
    union_keys = {key(r) for r in predictions}
    summary = dict(completed=True, protocol_sha256=sha(PROTOCOL),
        scope="One fixed late union of existing source-held-out OOF predictions, all121 and680 table events",
        score_semantics=protocol["score_semantics"], scores=scores,
        union_minus_controls={t: {name: {k: v for k, v in comparison.items()
            if k not in ("recovered_event_ids", "lost_event_ids")} for name, comparison in rows.items()}
            for t, rows in comparisons.items()},
        counts=dict(input_events={k: len(v) for k, v in inputs.items()}, same_frame_overlap=len(decisions),
            same_frame_winners=dict(Counter(r["selected_model"] for r in decisions)),
            same_frame_exact_ties=sum(r["exact_tie"] for r in decisions),
            union_unique_frames=len(winners), selected_events=len(predictions),
            selected_by_model=dict(Counter(r["selected_model"] for r in predictions)),
            selected_available_in_both_models=sum(len(r["available_models"]) == 2 for r in predictions),
            geometric_disagreements=len(geometry_differences)),
        output_frame_changes={name: dict(added=len(union_keys - {key(r) for r in rows}),
            removed=len({key(r) for r in rows} - union_keys)) for name, rows in inputs.items()},
        selection_seconds=selection_seconds, per_video=per_video,
        source_sha256={str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in sources},
        predictions_sha256=sha(out / "predictions.json"),
        matched_changes_sha256=sha(out / "matched_and_source_changes.json"),
        training_runs=0, model_runs=0, scoring_runs=2, variants=1,
        public15_used=False, protected33_used=False, network_calls=0, full_video_inference_fps=None,
        limitations=["Raw log-margins across heads are uncalibrated; ranking is only the frozen heuristic",
            "FP cost is net change in matched evaluation, not an invented per-event causal attribution",
            "Selected inputs were already postprocessed; union does not create missed upstream candidates",
            "CPU cached union/selection time excludes both models, decoding and detector; no full-runtime speed claim",
            "An individual source recovery is not an adoption rule; only this one frozen variant was evaluated"])
    save(out / "report.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/complete_union_v001")
    parser.add_argument("--summary", type=Path, default=EXP / "analysis/complete_union_v001.json")
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise ValueError("Preserve previous result; use fresh paths")
    args.output.mkdir(parents=True)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=1)
    save(args.output / "run_status.json", status)
    (args.output / "pid.txt").write_text(str(os.getpid()) + "\n", encoding="ascii")
    try:
        report = execute(args.output)
        save(args.summary, report)
        status.update(completed=True, exit_code=0)
        console = json.dumps(dict(strict={name: value["metrics"] for name, value in report["scores"]["strict"].items()},
            counts=report["counts"], changes={name: {k: row[k] for k in
                ("aggregate_delta", "source_macro_f1_delta", "recovered_events", "lost_events", "fp_cost_net")}
                for name, row in report["union_minus_controls"]["strict"].items()}))
        (args.output / "console.log").write_text(console + "\n", encoding="utf-8")
        print(console, flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        (args.output / "console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
