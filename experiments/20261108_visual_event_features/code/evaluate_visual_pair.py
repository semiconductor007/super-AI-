"""Apply paired dense OOF scores to the fixed full chain, then score once.

Sparse-window events, natural gap classification and the original LOFO table
prior are fixed. Gap spacing is re-applied to each new union, not copied from
the historical final gap outputs. This script performs no image/model forward.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

import train_visual_pair as h

EXP, ROOT = h.EXP, h.ROOT
read, lines, save, sha, relative, module = h.read, h.lines, h.save, h.sha, h.relative, h.module
OLD = h.OLD
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
GAP = ROOT / "experiments/20261107_masked_gap_decision"
TABLE = ROOT / "experiments/20261108_table_prior_potential/runs/table_prediction_evaluation_v001"
PRIOR_CODE = ROOT / "experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant/e06_v001/prior.py"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
PATHS = dict(
    allowed=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
    index=h.DATASET / "index.jsonl", dataset_manifest=h.DATASET / "manifest.json",
    folds=h.DATASET / "folds.json", historical_dense=OLD / "runs/lofo_v001/oof_probabilities.npy",
    fixed_window=ROOT / "experiments/20261104_event_presence_location/runs/lofo_v001/evaluation/window_events/predictions.json",
    natural_gap=GAP / "runs/lofo_v001/natural_oof.json",
    proposals=ROOT / "experiments/20261107_gap_contact_prototype/runs/gap_prototype_v001/proposals.jsonl",
    gap_reference=GAP / "runs/lofo_v001/predictions_by_video.json",
    table_priors=TABLE / "LOFO/MASKED/prior_receipts.json",
    table_reference=TABLE / "LOFO/MASKED/predictions_by_video.json",
    table_strict=TABLE / "LOFO/MASKED/strict.json", table_report=TABLE / "report.json",
    table_seal=TABLE / "prediction_seal.json", timeline=RESERVOIR / "training/timeline.json",
)
SPACING = .08


def event_identity(events):
    return [(e["candidate_id"], e["frame_id"], e["pts_seconds"], e["x"], e["y"]) for e in events]


def fixed_gap_admission(events, candidates, decisions, spacing=SPACING):
    """Exact original margin-order classification/spacing admission semantics."""
    current, accepted, rejected = list(events), [], []
    for candidate in sorted(candidates, key=lambda c: (-decisions[c["candidate_id"]]["margin"],
                                                       c["pts_seconds"], c["frame_id"])):
        decision = decisions[candidate["candidate_id"]]
        if decision["predicted_class"] != 0:
            rejected.append(dict(candidate_id=candidate["candidate_id"], reason="classified_non_table",
                                 predicted_class=decision["predicted_class"]))
            continue
        conflicts = [e["candidate_id"] for e in current if abs(e["pts_seconds"]-candidate["pts_seconds"]) < spacing]
        if conflicts:
            rejected.append(dict(candidate_id=candidate["candidate_id"], reason="minimum_interval_conflict",
                                 conflicts=conflicts))
        else:
            current.append(dict(candidate, selected_model="masked_gap_v001",
                probabilities=decision["probabilities"], margin=decision["margin"]))
            accepted.append(candidate["candidate_id"])
    current.sort(key=lambda e: (e["pts_seconds"], e["frame_id"]))
    return current, dict(accepted_ids=accepted, rejected=rejected, minimum_interval_seconds=spacing)


def APIs():
    sys.path.insert(0, str(h.RUNTIME))
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events
    prior = module("local_visual_fixed_table_prior", PRIOR_CODE)
    return select_events, combine_events, prior


def prepare_plan():
    paths = list(PATHS.values()) + [Path(__file__), EXP / "protocol_v001.json", PRIOR_CODE,
        GAP / "code/train_evaluate.py", SCORER,
        h.RUNTIME / "participant/event_decision_v001/selection.py",
        h.RUNTIME / "participant/event_union_v001/runtime.py"]
    allowed = set(read(PATHS["allowed"])["video_ids"])
    index = lines(PATHS["index"])
    if len(allowed) != 121 or len(index) != 17028 or {r["video_id"] for r in index} - allowed:
        raise ValueError("Frozen development candidate membership differs")
    return dict(schema="local_visual_full_chain_evaluation.v1", prepared=True,
        created_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={relative(p): sha(p) for p in sorted(set(paths))},
        candidates=17028, source_folds=10, videos=121, minimum_interval_seconds=SPACING,
        arms=["T", "TV"], scoring_tolerances_seconds=[0., .04], scoring_runs_planned=4,
        fixed_window="Original sparse-window OOF selected events",
        fixed_gap="All 116 natural proposals plus frozen source-held-out classifications; reapply admission per arm",
        fixed_table="Original three-anchor LOFO prior, final post-gate; no temporal-table candidate",
        historical_control="Rebuild original CPU dense+window+gap+table identities before scoring new arms",
        no_old_oof_scores_in_model_input=True, image_model_forwards=0, training_fits=0,
        scoring_runs=0, protected33_used=False, public15_used=False)


def load_fixed_context():
    allowed = set(read(PATHS["allowed"])["video_ids"])
    index = lines(PATHS["index"])
    rows_by_video, window = defaultdict(list), defaultdict(list)
    if len(allowed) != 121 or len(index) != 17028:
        raise ValueError("Frozen candidate scope differs")
    for i, row in enumerate(index):
        if row["row_index"] != i or row["video_id"] not in allowed:
            raise ValueError("Dense candidate order or scope differs")
        rows_by_video[row["video_id"]].append(row)
    for event in read(PATHS["fixed_window"]):
        vid = event["clip_id"]
        if vid not in allowed:
            raise ValueError("Window output outside development121")
        window[vid].append({k: v for k, v in event.items() if k not in ("clip_id", "native_frame_id")})
    proposals = {r["video_id"]: r for r in lines(PATHS["proposals"])}
    decisions_list = read(PATHS["natural_gap"])
    decisions = {r["candidate_id"]: r for r in decisions_list}
    if set(proposals) != allowed or len(decisions) != len(decisions_list) or len(decisions) != 116:
        raise ValueError("Gap scope or candidate uniqueness differs")
    candidate_ids = {c["candidate_id"] for p in proposals.values() for c in p["candidates"]}
    if len(decisions) != 116 or candidate_ids != set(decisions):
        raise ValueError("Every frozen natural proposal requires one OOF classification")
    folds = read(PATHS["folds"])["folds"]
    fold_by_video = {v: f["fold_id"] for f in folds for v in f["held_out_video_ids"]}
    if set(fold_by_video) != allowed:
        raise ValueError("Outer held-out video scope differs")
    for vid, proposal in proposals.items():
        if proposal["config"]["final_spacing_seconds"] != SPACING:
            raise ValueError("Frozen gap spacing differs")
        for candidate in proposal["candidates"]:
            decision = decisions[candidate["candidate_id"]]
            if decision["video_id"] != vid or decision["fold_id"] != fold_by_video[vid]:
                raise ValueError("Gap decision is not from the video's outer fold")
    priors = {r["video_id"]: r["prior"] for r in read(PATHS["table_priors"])}
    reference = {r["video_id"]: r["events"] for r in read(PATHS["table_reference"])}
    gap_reference = {r["video_id"]: r["events"] for r in read(PATHS["gap_reference"])}
    if set(priors) != allowed or set(reference) != allowed or set(gap_reference) != allowed:
        raise ValueError("Fixed prior/reference membership differs")
    report, seal = read(PATHS["table_report"]), read(PATHS["table_seal"])
    if (report["full121_predictions_used"] is not False or
        report["training_receipt"]["held_out_fits"] != 10 or
        report["training_receipt"]["full121_fit_evaluated"] is not False):
        raise ValueError("Table prior is not the original source-held-out cache")
    if sha(PATHS["table_reference"]) != seal["prediction_sha256"]["LOFO/MASKED"]:
        raise ValueError("Original final table prediction identity differs")
    return dict(allowed=allowed, index=index, rows_by_video=rows_by_video, window=window,
                proposals=proposals, decisions=decisions, priors=priors,
                reference=reference, gap_reference=gap_reference)


def full_chain(probabilities, context, api):
    select_events, combine_events, prior = api
    if probabilities.shape != (17028, 3) or not np.isfinite(probabilities).all():
        raise ValueError("Expected all original dense candidate OOF scores")
    outputs, receipts, pretable = [], [], {}
    config = prior.Config()
    for vid in sorted(context["allowed"]):
        rows = context["rows_by_video"][vid]
        ids = [r["row_index"] for r in rows]
        dense = select_events(rows, probabilities[ids], minimum_separation_seconds=SPACING)
        union = combine_events(dense, context["window"][vid], minimum_separation_seconds=SPACING)
        gap, admission = fixed_gap_admission(union, context["proposals"][vid]["candidates"], context["decisions"])
        selected, table = prior.select(gap, context["priors"][vid], config)
        outputs.append(dict(video_id=vid, events=selected))
        pretable[vid] = gap
        receipts.append(dict(video_id=vid, dense_events=len(dense), window_events=len(context["window"][vid]),
            union_events=len(union), gap_events=len(gap), final_events=len(selected),
            gap_admission=admission, table=table))
    return outputs, receipts, pretable


def control_check(context, api):
    probabilities = np.load(PATHS["historical_dense"], allow_pickle=False)
    outputs, receipts, pretable = full_chain(probabilities, context, api)
    for row in outputs:
        vid = row["video_id"]
        if event_identity(pretable[vid]) != event_identity(context["gap_reference"][vid]):
            raise ValueError("Historical dense/window/gap reconstruction differs: " + vid)
        if event_identity(row["events"]) != event_identity(context["reference"][vid]):
            raise ValueError("Historical full-chain table reconstruction differs: " + vid)
    return dict(passed=True, video_count=len(outputs), predictions=sum(len(r["events"]) for r in outputs),
        event_identity_fields=["candidate_id", "frame_id", "pts_seconds", "x", "y"],
        historical_gap_identity_exact=True, historical_table_identity_exact=True,
        model_forwards=0, scoring_runs=0,
        note="This checks frozen wiring; new GPU T is not assumed numerically equal to historical CPU")


def compact(result):
    return dict(metrics=result["metrics_on_evaluable_regions"],
        source_macro_f1=float(np.mean([r["f1"] for r in result["per_camera_family"]])),
        sources=result["per_camera_family"], total_predictions=result["total_predictions"])


def event_difference(before, after):
    old_metrics, new_metrics = before["metrics_on_evaluable_regions"], after["metrics_on_evaluable_regions"]
    old_sources = {r["camera_family"]: r for r in before["per_camera_family"]}
    source_by_clip = {clip: r["camera_family"] for r in before["per_camera_family"] for clip in r["clips"]}
    after_source_by_clip = {clip: r["camera_family"] for r in after["per_camera_family"] for clip in r["clips"]}
    assert source_by_clip == after_source_by_clip, "Compared source membership differs"

    def hit_sources(result):
        outcomes = {r["prediction_id"]: r for r in result["event_outcomes"]}
        assert len(outcomes) == len(result["event_outcomes"]), "Duplicate prediction IDs"
        matched = {}
        for pair in result["matching"]["pairs"]:
            prediction = outcomes[pair["prediction_id"]]
            assert prediction["assessment"] == "tp", "Matched prediction is not a TP"
            assert pair["event_id"] not in matched, "GT event matched more than once"
            matched[pair["event_id"]] = source_by_clip[prediction["clip_id"]]
        assert len(matched) == result["metrics_on_evaluable_regions"]["tp"], "TP inventory differs from score"
        return matched

    old_hits, new_hits = hit_sources(before), hit_sources(after)
    before_ids, after_ids = set(old_hits), set(new_hits)
    assert all(old_hits[event] == new_hits[event] for event in before_ids & after_ids)
    recovered_ids, lost_ids = after_ids-before_ids, before_ids-after_ids

    def fps(result):
        rows = [r for r in result["event_outcomes"] if r["assessment"] == "fp_in_evaluable_range"]
        inventory = {(r["clip_id"], r["candidate_id"], r["native_frame_id"]): r for r in rows}
        assert len(inventory) == len(rows), "Duplicate FP identities"
        assert len(rows) == result["metrics_on_evaluable_regions"]["fp"], "FP inventory differs from frozen score"
        by_source = Counter(source_by_clip[r["clip_id"]] for r in rows)
        assert all(by_source[r["camera_family"]] == r["fp"] for r in result["per_camera_family"]), \
            "Per-source FP inventory differs from frozen score"
        return inventory

    old_fp, new_fp = fps(before), fps(after)
    added_keys, removed_keys = new_fp.keys()-old_fp.keys(), old_fp.keys()-new_fp.keys()
    assert len(new_fp)-len(old_fp) == len(added_keys)-len(removed_keys)
    assert new_metrics["tp"]-old_metrics["tp"] == len(recovered_ids)-len(lost_ids)
    sources = []
    for row in after["per_camera_family"]:
        family = row["camera_family"]
        recovered = sorted(event for event in recovered_ids if new_hits[event] == family)
        lost = sorted(event for event in lost_ids if old_hits[event] == family)
        added_count = sum(source_by_clip[key[0]] == family for key in added_keys)
        removed_count = sum(source_by_clip[key[0]] == family for key in removed_keys)
        delta = {k: row[k]-old_sources[family][k] for k in ("tp", "fp", "fn", "f1")}
        assert delta["tp"] == len(recovered)-len(lost), "Source TP delta does not reconcile"
        assert delta["fp"] == added_count-removed_count, "Source FP delta does not reconcile"
        sources.append(dict(camera_family=family, delta=delta, recovered=len(recovered), lost=len(lost),
            recovered_event_ids=recovered, lost_event_ids=lost,
            before_fp_count=old_sources[family]["fp"], after_fp_count=row["fp"],
            added_fp_count=added_count, removed_fp_count=removed_count))
    return dict(recovered_event_ids=sorted(recovered_ids), lost_event_ids=sorted(lost_ids),
        recovered=len(recovered_ids), lost=len(lost_ids),
        added_fp=[new_fp[k] for k in sorted(added_keys)], removed_fp=[old_fp[k] for k in sorted(removed_keys)],
        before_fp_count=len(old_fp), after_fp_count=len(new_fp), retained_fp_count=len(old_fp.keys() & new_fp.keys()),
        added_fp_count=len(added_keys), removed_fp_count=len(removed_keys),
        delta={k: new_metrics[k]-old_metrics[k] for k in ("tp", "fp", "fn", "f1")}, per_source=sources,
        fp_difference_scope="Exact predicted-frame changes; nearby shifted predictions may describe the same physical event")


def execute(args):
    plan = read(args.prepared_plan)
    if plan["schema"] != "local_visual_full_chain_evaluation.v1":
        raise ValueError("Wrong frozen evaluation plan")
    for name, expected in plan["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Frozen evaluation input changed: " + name)
    context, api = load_fixed_context(), APIs()
    control = control_check(context, api)
    save(args.output / "historical_control.json", control)
    fit_report = read(args.paired_run / "report.json")
    if (fit_report["schema"] != "local_visual_paired_fit.v1" or fit_report["training_fits"] != 20 or
        fit_report["scoring_runs"] != 0 or fit_report["protected33_used"] is not False):
        raise ValueError("Paired training is incomplete or has incompatible scope")
    predictions, seals = {}, {}
    for arm in ("T", "TV"):
        path = args.paired_run / arm / "oof_probabilities.npy"
        if sha(path) != fit_report["output_sha256"][arm]:
            raise ValueError("Paired OOF output changed: " + arm)
        predictions[arm], receipts, _ = full_chain(np.load(path, allow_pickle=False), context, api)
        save(args.output / arm / "predictions_by_video.json", predictions[arm])
        save(args.output / arm / "chain_receipts.json", receipts)
        seals[arm] = sha(args.output / arm / "predictions_by_video.json")
    save(args.output / "prediction_seal.json", dict(predictions=seals,
        paired_fit_report_sha256=sha(args.paired_run / "report.json"),
        evaluation_plan_sha256=sha(args.prepared_plan), sealed_utc=datetime.now(timezone.utc).isoformat(),
        no_new_timeline_read_before_prediction_seal=True, historical_control=control))
    scorer = module("local_visual_fixed_temporal_scorer", SCORER)
    timeline = read(PATHS["timeline"])
    if set(scorer.validate_timeline(timeline)) != context["allowed"]:
        raise ValueError("Evaluation timeline outside development121")
    details = {}
    for arm in ("T", "TV"):
        if sha(args.output / arm / "predictions_by_video.json") != seals[arm]:
            raise ValueError("Sealed predictions changed")
        flat = [dict(**{k: v for k, v in event.items() if k not in ("clip_id", "native_frame_id")},
                     clip_id=row["video_id"], native_frame_id=event["frame_id"])
                for row in predictions[arm] for event in row["events"]]
        details[arm] = {}
        for label, tolerance in (("strict", 0.), ("tolerance40ms", .04)):
            result = scorer.evaluate(timeline, flat, tolerance)
            if result["eligible_positive_events"] != 680:
                raise ValueError("Complete temporal evaluation denominator changed")
            save(args.output / arm / (label+".json"), result)
            details[arm][label] = result
            status = read(args.output / "run_status.json")
            status["scoring_runs"] += 1
            save(args.output / "run_status.json", status)
    baseline = read(PATHS["table_strict"])
    comparisons = {"TV_versus_T": event_difference(details["T"]["strict"], details["TV"]["strict"]),
                   "T_versus_historical": event_difference(baseline, details["T"]["strict"]),
                   "TV_versus_historical": event_difference(baseline, details["TV"]["strict"])}
    save(args.output / "event_differences.json", comparisons)
    summary = {name: {k: v for k, v in comparison.items() if k not in
                      ("added_fp", "removed_fp", "recovered_event_ids", "lost_event_ids")}
               for name, comparison in comparisons.items()}
    for name, comparison in comparisons.items():
        summary[name].update(added_fp_count=len(comparison["added_fp"]), removed_fp_count=len(comparison["removed_fp"]))
    save(args.output / "report.json", dict(schema="local_visual_full_chain_result.v1",
        results={arm: {label: compact(result) for label, result in values.items()} for arm, values in details.items()},
        historical_baseline=compact(baseline), comparisons=summary,
        full_event_differences_sha256=sha(args.output / "event_differences.json"),
        control=control, scoring_runs=4, training_fits=0, image_model_forwards=0,
        protected33_used=False, public15_used=False, full_inference_fps=None,
        scope="Repeated-development source-held-out temporal evaluation, not independent blind or official XY score"))


def synthetic_checks():
    def candidate(name, when, frame):
        return dict(candidate_id=name, pts_seconds=when, frame_id=frame, x=1., y=2.)
    near, far, rejected = candidate("near", 1.04, 26), candidate("far", 1.2, 30), candidate("hit", 2., 50)
    decisions = {"near": dict(predicted_class=0, margin=2., probabilities=[.8, .1, .1]),
                 "far": dict(predicted_class=0, margin=1., probabilities=[.7, .2, .1]),
                 "hit": dict(predicted_class=1, margin=-1., probabilities=[.1, .8, .1])}
    parent = candidate("parent", 1., 25)
    old, old_receipt = fixed_gap_admission([parent], [near, far, rejected], decisions)
    new, new_receipt = fixed_gap_admission([], [near, far, rejected], decisions)
    assert old_receipt["accepted_ids"] == ["far"]
    assert new_receipt["accepted_ids"] == ["near", "far"]
    assert parent in old and "hit" not in {r["candidate_id"] for r in new}
    # A newly selected dense event must also be allowed to suppress an old gap.
    changed, receipt = fixed_gap_admission([candidate("new_parent", 1.22, 31)], [far], decisions)
    assert not receipt["accepted_ids"] and len(changed) == 1
    return dict(passed=True, checks=dict(gaps_reconsidered_after_parent_deletion=True,
        new_dense_event_can_suppress_old_gap=True, classified_non_table_rejected=True,
        original_union_events_preserved_during_gap_addition=True),
        real_scoring_runs=0, real_model_forwards=0, training_fits=0,
        source_sha256=sha(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--prepare-plan", action="store_true")
    action.add_argument("--check-semantics", action="store_true")
    action.add_argument("--check-control", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--paired-run", type=Path)
    parser.add_argument("--prepared-plan", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing output; choose a fresh path")
    if args.prepare_plan or args.check_semantics or args.check_control:
        result = (prepare_plan() if args.prepare_plan else synthetic_checks() if args.check_semantics else
                  control_check(load_fixed_context(), APIs()))
        save(args.output, result)
        print(json.dumps(result), flush=True)
        return 0
    if args.prepared_plan is None or args.paired_run is None:
        parser.error("--execute requires --prepared-plan and --paired-run")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        completed=False, scoring_runs=0, exit_code=1, image_model_forwards=0,
        training_fits=0, protected33_used=False, public15_used=False)
    save(args.output / "run_status.json", status)
    code = 1
    try:
        execute(args)
        code = 0
    except BaseException:
        traceback.print_exc()
    finally:
        status = read(args.output / "run_status.json")
        status.update(completed=code == 0, exit_code=code,
            ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(code)+"\n", encoding="ascii")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
