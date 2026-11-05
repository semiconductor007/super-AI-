"""Four fixed local/context outputs; reuse saved controls without rescoring them.

The trainer calls evaluate(run_directory, index, local_probs, corrected_probs,
allowed_video_ids) only after all ten held-source predictions are complete.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
import sys

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261105_coverage_aware_events"
HELPER = PARENT / "code/train_dense_context.py"
_spec = importlib.util.spec_from_file_location("local_context_parent_evaluation_helpers", HELPER)
parent = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(parent)
read, lines, save, sha = parent.read, parent.lines, parent.save, parent.sha
module, compact, compare, relative = parent.module, parent.compact, parent.compare, parent.relative
SCORER, TIMELINE, CONTROL_RUN = parent.SCORER, parent.TIMELINE, parent.CONTROL_RUN
LOCAL_DIAGNOSIS = EXP / "analysis/local_capability_diagnosis_v001.json"
COVERAGE = PARENT / "analysis/coverage_diagnosis_v001.json"
PARENT_REPORT = PARENT / "runs/lofo_v001/report.json"
WINDOW_PREDICTIONS = parent.WINDOW / "runs/lofo_v001/evaluation/window_events/predictions.json"
CONTROL_PATHS = {
    "old_complete_2d": CONTROL_RUN / "previous_complete_2d",
    "original_window": CONTROL_RUN / "window",
    "old_window_union": CONTROL_RUN / "union",
    "dense_context": PARENT / "runs/lofo_v001/evaluation/dense_context",
    "window_dense_union": PARENT / "runs/lofo_v001/evaluation/window_dense_union",
}
NEW_OUTPUTS = (
    "expanded_local", "window_expanded_local_union",
    "local_context", "window_local_context_union",
)
TOLERANCES = (("strict", 0.), ("tolerance40ms", .04))


def source_paths():
    """Exact evaluation dependencies to include in the trainer's pre-fit seal."""
    paths = [Path(__file__), HELPER, EXP / "protocol_v001.json", SCORER, TIMELINE,
             parent.ALLOWED, parent.OLD_INDEX, LOCAL_DIAGNOSIS, COVERAGE,
             PARENT_REPORT, WINDOW_PREDICTIONS]
    for directory in CONTROL_PATHS.values():
        paths.extend(directory / name for name in
                     ("predictions.json", "strict.json", "tolerance40ms.json"))
    # combine_events imports the unchanged branch runtimes; seal those sources too.
    for package in ("event_decision_v001", "event_window_v001", "event_union_v001"):
        paths.extend(sorted((parent.RUNTIME / "participant" / package).glob("*.py")))
    return sorted(set(paths))


def evaluate(out, index, local_probs, corrected_probs, allowed):
    """Write four arms under run/evaluation and return the report's evaluation dict."""
    out = Path(out) / "evaluation"
    allowed = set(allowed)
    assert allowed == set(read(parent.ALLOWED)["video_ids"]) and len(allowed) == 121
    assert len(index) == 17028 and [r["row_index"] for r in index] == list(range(len(index)))
    assert {r["video_id"] for r in index} <= allowed
    cfg = read(EXP / "protocol_v001.json")
    assert tuple(cfg["controls"]["new_outputs"]) == NEW_OUTPUTS
    assert set(cfg["controls"]["fixed_existing"]) == set(CONTROL_PATHS)
    previous = read(PARENT_REPORT)["evaluation"]
    assert sha(SCORER) == previous["evaluator_sha256"]
    assert sha(TIMELINE) == previous["timeline_sha256"]
    scorer = module("local_context_frozen_event_evaluator", SCORER)
    timeline = read(TIMELINE)
    assert {c["clip_id"] for c in timeline["clips"]} == allowed

    sys.path.insert(0, str(parent.RUNTIME))
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events

    details = {arm: {label: read(directory / (label + ".json"))
                     for label, _ in TOLERANCES}
               for arm, directory in CONTROL_PATHS.items()}
    hashes = {relative(directory / name): sha(directory / name)
              for directory in CONTROL_PATHS.values()
              for name in ("predictions.json", "strict.json", "tolerance40ms.json")}
    fixed_window = read(CONTROL_PATHS["original_window"] / "predictions.json")
    assert fixed_window == read(WINDOW_PREDICTIONS)
    old_keys = {(r["video_id"], r["native_frame"]) for r in lines(parent.OLD_INDEX)}
    assert len(old_keys) == 8466
    assert old_keys <= {(r["video_id"], r["native_frame"]) for r in index}
    assert all((p["clip_id"], p["native_frame_id"]) in old_keys for p in fixed_window)
    rows_by_video, window_by_video = defaultdict(list), defaultdict(list)
    for row in index:
        rows_by_video[row["video_id"]].append(row)
    for prediction in fixed_window:
        window_by_video[prediction["clip_id"]].append(prediction)

    new_predictions = {}
    for arm, union_arm, raw in (
        ("expanded_local", "window_expanded_local_union", local_probs),
        ("local_context", "window_local_context_union", corrected_probs),
    ):
        probabilities = np.asarray(raw)
        assert probabilities.shape == (len(index), 3) and np.isfinite(probabilities).all()
        selected, combined_predictions = [], []
        for video in sorted(allowed):
            rows = rows_by_video[video]
            events = select_events(rows, probabilities[[r["row_index"] for r in rows]],
                                   minimum_separation_seconds=.08)
            selected.extend(dict(clip_id=video, native_frame_id=p["frame_id"], **p) for p in events)
            combined = combine_events(events, window_by_video[video], minimum_separation_seconds=.08)
            for p in combined:
                p["selected_model"] = arm if p["selected_model"] == "old" else "original_window"
                p["available_models"] = sorted(arm if s == "old" else "original_window"
                                                for s in p["available_models"])
                combined_predictions.append(dict(clip_id=video, native_frame_id=p["frame_id"], **p))
        new_predictions[arm] = selected
        new_predictions[union_arm] = combined_predictions

    for arm in NEW_OUTPUTS:
        predictions = new_predictions[arm]
        save(out / arm / "predictions.json", predictions)
        details[arm] = {}
        for label, tolerance in TOLERANCES:
            result = scorer.evaluate(timeline, predictions, tolerance)
            assert result["eligible_positive_events"] == 680
            save(out / arm / (label + ".json"), result)
            details[arm][label] = result
    reports = {arm: {label: compact(result) for label, result in bylabel.items()}
               for arm, bylabel in details.items()}
    changes = {}
    for arm in NEW_OUTPUTS:
        controls = list(CONTROL_PATHS)
        if arm == "local_context":
            controls.append("expanded_local")
        elif arm == "window_local_context_union":
            controls.append("window_expanded_local_union")
        changes[arm] = {label: {control: compare(details[arm][label], details[control][label])
                                for control in controls} for label, _ in TOLERANCES}
    save(out / "matched_event_changes.json", changes)

    coverage = read(COVERAGE)
    cohorts = {g: {r["event_id"] for r in coverage["event_details"] if g in r["target_groups"]}
               for g in ("no_candidate28", "no_positive_window133", "family10_old_lost16")}
    assert [len(cohorts[g]) for g in cohorts] == [28, 133, 16]
    cohorts["old_local_only25"] = set(read(LOCAL_DIAGNOSIS)["available_local_complement"]["event_ids"])
    assert len(cohorts["old_local_only25"]) == 25
    family_by_video = {c["clip_id"]: c["camera_family"] for c in timeline["clips"]}
    targeted = {}
    for arm, bylabel in details.items():
        result = bylabel["strict"]
        missed = set(result["missed_event_ids"])
        targets = {group: dict(events=len(ids), matched=len(ids - missed),
                              matched_event_ids=sorted(ids - missed), missed_event_ids=sorted(ids & missed))
                   for group, ids in cohorts.items()}
        for kind, is_new in (("new", True), ("inherited", False)):
            outputs = [p for p in result["event_outcomes"]
                       if ((p["clip_id"], p["native_frame_id"]) not in old_keys) == is_new]
            targets[kind + "_candidate_output_contribution"] = dict(
                outputs=len(outputs), assessments=dict(Counter(p["assessment"] for p in outputs)),
                by_family={family: dict(Counter(p["assessment"] for p in outputs
                                               if family_by_video[p["clip_id"]] == family))
                           for family in sorted(set(family_by_video.values()))},
                predictions=outputs,
                caveat="Output frame support and saved one-to-one matching, not an independent-module causal gain")
        targeted[arm] = targets
    detailed_path = out / "targeted_diagnostics.json"
    save(detailed_path, targeted)
    summary_targets = {
        arm: {name: ({k: v for k, v in values.items() if k != "predictions"}
                     if name.endswith("_candidate_output_contribution") else values)
              for name, values in targets.items()}
        for arm, targets in targeted.items()
    }
    summary = dict(
        arms=reports, comparisons=changes, targeted_diagnostics=summary_targets,
        targeted_diagnostics_detail=dict(path=relative(detailed_path), sha256=sha(detailed_path)),
        reused_control_source_sha256=hashes, control_scoring_runs=0, new_scoring_runs=8,
        evaluator_sha256=sha(SCORER), timeline_sha256=sha(TIMELINE),
        cohort_source_sha256={relative(p): sha(p) for p in (COVERAGE, LOCAL_DIAGNOSIS)},
        full_video_inference_fps=None, official_score=None, independent_generalization=False,
        candidate_support_reference="Original8466 observed positions; cohorts use strict interval matching",
        window_membership="Unchanged original sparse-window OOF predictions; no dense-window reinterpretation",
        public15_used=False, protected33_used=False, new_model_forward_calls=0)
    save(out / "summary.json", summary)
    return summary
