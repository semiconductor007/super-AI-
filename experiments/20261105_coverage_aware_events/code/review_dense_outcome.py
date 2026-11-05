"""One bounded reading of saved dense/union matches and OOF decision states."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/lofo_v001"
OLD = ROOT / "experiments/20261105_disagreement_fusion/runs/fusion_lofo_v001/evaluation"


def read(p): return json.loads(p.read_text(encoding="utf-8-sig"))
def lines(p): return [json.loads(s) for s in p.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def key(p): return p.get("clip_id", p.get("video_id")), p.get("native_frame_id", p.get("native_frame"))


def main():
    paths = dict(old_union=OLD/"union/strict.json", window=OLD/"window/strict.json",
        dense=RUN/"evaluation/dense_context/strict.json", combined=RUN/"evaluation/window_dense_union/strict.json",
        coverage=EXP/"analysis/coverage_diagnosis_v001.json", index=EXP/"runs/dataset_v001/index.jsonl",
        original_index=ROOT/"experiments/20261104_event_decision_rebuild/runs/dataset_v002/index.jsonl",
        scores=RUN/"oof_probabilities.npy",
        timeline=ROOT/"experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json",
        policy=ROOT/"experiments/20261102_research_foundation/data/development_videos.json")
    results = {arm:read(paths[arm]) for arm in ("old_union", "window", "dense", "combined")}
    hits = {arm:{p["event_id"] for p in r["matching"]["pairs"]} for arm,r in results.items()}
    allowed = set(read(paths["policy"])["video_ids"])
    clips = {c["clip_id"]:c for c in read(paths["timeline"])["clips"]}
    assert len(allowed) == 121 and set(clips) == allowed
    index, scores = lines(paths["index"]), np.load(paths["scores"], allow_pickle=False)
    assert len(index) == len(scores) == 17028 and all(r["video_id"] in allowed for r in index)
    original = {key(r) for r in lines(paths["original_index"])}
    assert len(original) == 8466
    coverage = read(paths["coverage"])
    cohorts = {g:{r["event_id"] for r in coverage["event_details"] if g in r["target_groups"]}
        for g in ("no_candidate28", "no_positive_window133")}
    recovered, lost = hits["combined"]-hits["old_union"], hits["old_union"]-hits["combined"]
    assert len(recovered) == 19 and len(lost) == 25
    cohort = cohorts["no_positive_window133"]
    cohort_recovered, cohort_lost = recovered & cohort, lost & cohort
    cohort_result = dict(size=len(cohort), old_hits=len(hits["old_union"] & cohort),
        new_hits=len(hits["combined"] & cohort), recovered_event_ids=sorted(cohort_recovered),
        lost_event_ids=sorted(cohort_lost), recovered_from_original_no_candidate=sorted(cohort_recovered & cohorts["no_candidate28"]),
        recovered_with_original_candidate=sorted(cohort_recovered-cohorts["no_candidate28"]))
    support = {}
    for arm in ("dense", "combined"):
        r = results[arm]
        matched = {p["prediction_id"]:p["event_id"] for p in r["matching"]["pairs"]}
        new_rows = [p for p in r["event_outcomes"] if key(p) not in original]
        new_tp_events = {matched[p["prediction_id"]] for p in new_rows if p["assessment"] == "tp"}
        support[arm] = dict(new_support_outcomes=dict(Counter(p["assessment"] for p in new_rows)),
            original_support_outcomes=dict(Counter(p["assessment"] for p in r["event_outcomes"] if key(p) in original)),
            new_support_tp_events_previously_old_union_hit=sorted(new_tp_events & hits["old_union"]),
            new_support_tp_events_recovered_vs_old_union=sorted(new_tp_events-hits["old_union"]))
    by_video = defaultdict(list)
    for r in index: by_video[r["video_id"]].append(r)
    outputs = {arm:defaultdict(list) for arm in ("dense", "combined")}
    for arm in outputs:
        for p in results[arm]["event_outcomes"]: outputs[arm][p["clip_id"]].append(p)
    events = {e["event_id"]:dict(e, video_id=vid, family=c["camera_family"])
        for vid,c in clips.items() for e in c["events"]}
    diagnoses = []
    for eid in sorted(lost):
        e = events[eid]
        vid, (a,b) = e["video_id"], e["frame_interval"]
        rows = [r for r in by_video[vid] if a <= r["native_frame"] <= b]
        passed = [r for r in rows if scores[r["row_index"],0] > max(scores[r["row_index"],1:])]
        dense_inside = [p for p in outputs["dense"][vid] if a <= p["native_frame_id"] <= b]
        combined_inside = [p for p in outputs["combined"][vid] if a <= p["native_frame_id"] <= b]
        if not rows: stage = "no_candidate"
        elif not passed: stage = "no_table_winner_inside_GT_interval"
        elif not dense_inside: stage = "dense_final_80ms_selection"
        elif not combined_inside: stage = "union_final_80ms_selection"
        else: stage = "matching_competition"
        best = max(rows, key=lambda r: math.log(max(float(scores[r["row_index"],0]),1e-30))-
            math.log(max(float(max(scores[r["row_index"],1:])),1e-30)), default=None)
        best_prob = scores[best["row_index"]].tolist() if best is not None else None
        conflict_evidence = []
        if stage == "dense_final_80ms_selection":
            for r in passed:
                conflict_evidence.append(dict(frame_id=r["native_frame"], pts_seconds=r["native_pts_seconds"],
                    probabilities=scores[r["row_index"]].tolist(), selected_conflicts=[
                        dict(frame_id=p["native_frame_id"], pts_seconds=p["pts_seconds"], reward=p["reward"])
                        for p in outputs["dense"][vid] if abs(p["pts_seconds"]-r["native_pts_seconds"]) < .08-1e-12]))
        diagnoses.append(dict(event_id=eid, video_id=vid, family=e["family"], frame_interval=[a,b],
            original_window_hit=eid in hits["window"], dense_hit=eid in hits["dense"],
            first_observable_failure=stage, candidate_frames=[r["native_frame"] for r in rows],
            table_winner_frames=[r["native_frame"] for r in passed],
            best_class=("table", "racket", "background")[int(np.argmax(best_prob))] if best_prob is not None else None,
            best_frame=best["native_frame"] if best is not None else None, best_probabilities=best_prob,
            dense_inside=dense_inside, combined_inside=combined_inside, conflicts=conflict_evidence))
    family05 = {arm:next(f for f in r["per_camera_family"] if f["camera_family"] == "family_05") for arm,r in results.items()}
    f05_ids = {eid for eid,e in events.items() if e["family"] == "family_05"}
    family05["union_recovers_vs_dense"] = sorted((hits["combined"]-hits["dense"]) & f05_ids)
    family05["union_loses_vs_dense"] = sorted((hits["dense"]-hits["combined"]) & f05_ids)
    result = dict(schema="dense_outcome_review.v1", generated_utc=datetime.now(timezone.utc).isoformat(),
        combined_vs_old_union=dict(recovered=19, lost=25, recovered_event_ids=sorted(recovered), lost_event_ids=sorted(lost)),
        no_positive_window133=cohort_result, support_contribution=support, family05=family05,
        lost25_stage_counts=dict(Counter(r["first_observable_failure"] for r in diagnoses)),
        lost25_rejected_best_classes=dict(Counter(r["best_class"] for r in diagnoses if r["first_observable_failure"] == "no_table_winner_inside_GT_interval")),
        lost25_diagnostics=diagnoses, inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths.values()},
        source_sha256=sha(Path(__file__)), new_model_forward=0, scoring_runs=0, training_runs=0,
        public15_used=False, protected33_used=False, ssh=False,
        interpretation=["This architecture has center-class scores, no independent window-existence gate or location head; no table winner in the legal interval cannot be split into existence versus localization causation.",
            "A legal winning candidate absent from dense final output is traced to the fixed final selector, with saved conflicting output evidence; no threshold or rerun.",
            "New-support TP counts are prediction identities; some replace old-support matches of the same physical event and are not new recovered events.",
            "Single-source-video degradation and compensation are development evidence, not hidden generalization or a reason for a source-specific patch."])
    out = EXP/"analysis/outcome_review_v001.json"
    with out.open("x", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps(dict(recovered=19,lost=25,cohort133={k:v for k,v in cohort_result.items() if not isinstance(v,list)},
        cohort133_recovered=len(cohort_recovered),cohort133_lost=len(cohort_lost),
        cohort133_newly_covered=len(cohort_recovered & cohorts["no_candidate28"]),
        support=support,stages=result["lost25_stage_counts"],rejected=result["lost25_rejected_best_classes"],family05=family05),ensure_ascii=False))


if __name__ == "__main__": main()
