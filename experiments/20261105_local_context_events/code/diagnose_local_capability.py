"""Read saved121 OOF matching to identify retained local-expert capability."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OLD = ROOT / "experiments/20261105_disagreement_fusion/runs/fusion_lofo_v001/evaluation"
DENSE = ROOT / "experiments/20261105_coverage_aware_events"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started, tick = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    paths = dict(policy=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        local=OLD / "previous_complete_2d/strict.json", window=OLD / "window/strict.json", old_union=OLD / "union/strict.json",
        dense=DENSE / "runs/lofo_v001/evaluation/dense_context/strict.json",
        dense_union=DENSE / "runs/lofo_v001/evaluation/window_dense_union/strict.json",
        outcome_review=DENSE / "analysis/outcome_review_v001.json", comparison=DENSE / "analysis/comparison_v001.json",
        changes=DENSE / "runs/lofo_v001/evaluation/matched_event_changes.json")
    allowed = set(read(paths["policy"])["video_ids"])
    assert len(allowed) == 121
    arms = ("local", "window", "old_union", "dense", "dense_union")
    results = {arm:read(paths[arm]) for arm in arms}
    hits, matching, by_frame = {}, {}, {}
    families = {clip: family["camera_family"] for family in results["old_union"]["per_camera_family"] for clip in family["clips"]}
    assert set(families) == allowed
    eligible = set(results["old_union"]["matching"]["adjacency"])
    assert len(eligible) == 680
    for arm, result in results.items():
        assert set(result["matching"]["adjacency"]) == eligible
        assert all(row["clip_id"] in allowed for row in result["event_outcomes"])
        predictions = {row["prediction_id"]:row for row in result["event_outcomes"]}
        matching[arm] = {pair["event_id"]:predictions[pair["prediction_id"]] for pair in result["matching"]["pairs"]}
        hits[arm] = set(matching[arm])
        by_frame[arm] = {(row["clip_id"],row["native_frame_id"]):row for row in result["event_outcomes"]}
        assert len(by_frame[arm]) == len(result["event_outcomes"])
    lost = hits["old_union"] - hits["dense_union"]
    expected_lost = set(read(paths["changes"])["window_dense_union"]["strict"]["union"]["lost_event_ids"])
    review = read(paths["outcome_review"])
    stages = {row["event_id"]:row for row in review["lost25_diagnostics"]}
    assert lost == expected_lost == set(stages) and len(lost) == 25
    assert not (hits["window"] - hits["dense_union"])

    details = []
    for event_id in sorted(lost):
        previous = matching["old_union"][event_id]
        key = (previous["clip_id"], previous["native_frame_id"])
        local = matching["local"].get(event_id)
        details.append(dict(event_id=event_id, video_id=previous["clip_id"], family=families[previous["clip_id"]],
            saved_hits={arm:event_id in hits[arm] for arm in arms},
            old_union_matched_frame=previous["native_frame_id"],
            old_union_selected_model=previous.get("selected_model"),
            old_union_available_models=previous.get("available_models"),
            original_local_matched_frame=None if local is None else local["native_frame_id"],
            old_union_frame_is_local_output=key in by_frame["local"],
            old_union_frame_is_window_output=key in by_frame["window"],
            old_union_frame_still_dense_union_output=key in by_frame["dense_union"],
            current_assessment_of_same_frame=by_frame["dense_union"].get(key,{}).get("assessment"),
            saved_dense_first_failure=stages[event_id]["first_observable_failure"],
            saved_dense_best_class=stages[event_id]["best_class"]))
    local_complement = hits["local"] - hits["dense_union"]
    local_extra = local_complement - lost
    local_fp = {key for key,row in by_frame["local"].items() if row["assessment"] == "fp_in_evaluable_range"}
    current_frames = set(by_frame["dense_union"])
    absent_local_fp = local_fp - current_frames
    absent_local_outputs = set(by_frame["local"]) - current_frames
    family_rows = []
    for family in sorted(set(families.values())):
        loss_rows = [row for row in details if row["family"] == family]
        complement = {eid for eid in local_complement if families[matching["local"][eid]["clip_id"]] == family}
        old_fp_here = {key for key in local_fp if families[key[0]] == family}
        family_rows.append(dict(family=family, original_union_lost_events=len(loss_rows),
            local_matches_lost_events=sum(row["saved_hits"]["local"] for row in loss_rows),
            selected_local_in_original_union=sum(row["old_union_selected_model"] == "old" for row in loss_rows),
            window_matches_lost_events=sum(row["saved_hits"]["window"] for row in loss_rows),
            local_correct_event_complement=len(complement),
            complement_outside_original25=len(complement-lost),
            original_local_fp_frames=len(old_fp_here),
            original_local_fp_frames_absent_current=len(old_fp_here-current_frames)))
    report = dict(schema="preserved_local_capability_from_saved121_matching.v1", started_utc=started,
        scope="Original25 old-union lost events, plus finite saved local-expert complement and FP frame exposure; no new event scoring or oracle output construction",
        original25=dict(events=len(lost), saved_local_hits=len(lost & hits["local"]),
            saved_window_hits=len(lost & hits["window"]), saved_dense_hits=len(lost & hits["dense"]),
            original_union_selected_models=dict(Counter(row["old_union_selected_model"] for row in details)),
            old_union_frames_in_local_outputs=sum(row["old_union_frame_is_local_output"] for row in details),
            old_union_frames_in_window_outputs=sum(row["old_union_frame_is_window_output"] for row in details),
            old_union_frames_still_current=sum(row["old_union_frame_still_dense_union_output"] for row in details),
            saved_dense_failure_states=dict(Counter(row["saved_dense_first_failure"] for row in details))),
        available_local_complement=dict(events=len(local_complement), among_original25=len(local_complement & lost),
            outside_original25=len(local_extra), event_ids=sorted(local_complement),
            interpretation="Events already matched by the frozen local expert but missed by current dense+window. This is available complementary capability, not an achievable extra-TP score; accepting all correct choices would use GT and ignores conflicts/FP."),
        false_positive_exposure=dict(original_local_fp_frames=len(local_fp),
            original_local_fp_frames_already_current=len(local_fp & current_frames),
            current_assessment_of_retained_local_fp_frames=dict(Counter(by_frame["dense_union"][key]["assessment"] for key in local_fp & current_frames)),
            original_local_fp_frames_absent_current=len(absent_local_fp),
            all_local_output_frames_absent_current=len(absent_local_outputs),
            original_assessments_of_absent_local_output_frames=dict(Counter(by_frame["local"][key]["assessment"] for key in absent_local_outputs)),
            interpretation="Absent old FP frames are exposure if local outputs are indiscriminately restored. Not a predicted netFP increase; final conflict selection and one-to-one matching can change assessments."),
        per_family=family_rows, lost25_event_details=details,
        extra_local_complement_event_details=[dict(event_id=eid,video_id=matching["local"][eid]["clip_id"],
            frame=matching["local"][eid]["native_frame_id"],family=families[matching["local"][eid]["clip_id"]],
            old_union_hit=eid in hits["old_union"], window_hit=eid in hits["window"], dense_hit=eid in hits["dense"])
            for eid in sorted(local_extra)],
        input_sha256={path.relative_to(ROOT).as_posix():sha(path) for path in paths.values()},
        source_sha256=sha(Path(__file__)), command=sys.argv, new_model_calls=0, training_runs=0, scoring_runs=0,
        public15_used=False, protected33_used=False, ssh=False,
        limitations=["Existing repeated-development source-LOFO matching, not independent generalization or official XY score.",
            "Branch attribution uses recorded selected_model and native frame membership, not an inferred causal training explanation.",
            "Old local model may contain usable decisions without being uniformly stronger; no thresholds or ideal merger are evaluated."],
        ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-tick, exit_code=0)
    target = EXP / "analysis/local_capability_diagnosis_v001.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x",encoding="utf-8") as stream:
        json.dump(report,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write("\n")
    print(json.dumps({k:v for k,v in report.items() if k in ("original25", "false_positive_exposure", "per_family")}, ensure_ascii=False, indent=2))
    print(json.dumps({k:v for k,v in report["available_local_complement"].items() if k != "event_ids"},ensure_ascii=False))


if __name__ == "__main__":
    main()
