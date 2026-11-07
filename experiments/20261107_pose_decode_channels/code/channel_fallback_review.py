"""Describe the sealed single comparison; no forward, rescoring or rule change."""
from collections import Counter
from pathlib import Path
import json
import hashlib

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/channel_fallback_replay_v001"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    report = read(EXP / "analysis/channel_fallback_result_v001.json")
    control = read(ROOT / "experiments/20261107_masked_gap_decision/runs/lofo_v001/strict.json")
    candidate = read(RUN / "fixed_channel_fallback/strict.json")
    differences = read(RUN / "event_differences.json")
    replacements = {r["video_id"]:{c["native_frame"]:c for c in r["changes"]}
                    for r in read(RUN / "replacements.json")}
    observations = {}
    with (ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/observations.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not row["center_is_padding"]:
                observations[(row["video_id"], row["native_frame"])] = row["detection"]
    timeline = read(ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json")
    clips = {c["clip_id"]:c for c in timeline["clips"]}
    events = {e["event_id"]:(c["clip_id"], e) for c in clips.values() for e in c["events"]}
    matches = []
    for score in (control, candidate):
        outcomes = {p["prediction_id"]:p for p in score["event_outcomes"]}
        matches.append({r["event_id"]:outcomes[r["prediction_id"]] for r in score["matching"]["pairs"]})

    def describe(prediction, event_id=None):
        vid, frame = prediction["clip_id"], prediction["native_frame_id"]
        direct = replacements[vid].get(frame)
        is_gap = prediction.get("selected_model") == "masked_gap_v001"
        old_observation = observations[(vid, frame)]
        if is_gap:
            category = "inferred_gap_event_not_a_direct_detected_ball_coordinate"
        elif direct:
            category = "event_center_is_replaced_observation"
        else:
            category = "unchanged_original_observation_selected_after_context_or_selection_changed"
        pool_membership = {}
        local_events = {}
        gap_at_frame = {}
        for arm in ("original_ch1", "fixed_channel_fallback"):
            pool = read(RUN / arm / vid / "candidate_pool.json")
            pool_membership[arm] = [dict(candidate_id=c["candidate_id"], sources=c["sources"])
                                    for c in pool if c["native_frame"] == frame]
            receipt = read(RUN / arm / vid / "gap_receipt.json")
            gap_at_frame[arm] = [p for p in receipt["proposals"] if abs(p["frame_id"]-frame) <= 1]
            rows = read(RUN / arm / "predictions_by_video.json")
            local_events[arm] = [p for row in rows if row["video_id"] == vid for p in row["events"]
                                 if abs(p["frame_id"]-frame) <= 5]
        event = events[event_id][1] if event_id else None
        return dict(video_id=vid, event_id=event_id,
            original_label=None if event is None else {k:event[k] for k in ("kind","frame_interval","pts_interval_seconds")},
            inspected_prediction=prediction, change_category=category, center_replacement=direct,
            original_center_detection=old_observation,
            original_center_reliable=old_observation is not None and old_observation["conf"] >= .75,
            nearby_replacements=[r for f,r in replacements[vid].items() if abs(f-frame) <= 8],
            same_frame_candidate_membership=pool_membership, nearby_gap_proposals=gap_at_frame,
            nearby_final_events=local_events,
            suggested_native_frames=list(range(max(0,frame-2),min(clips[vid]["frame_count"],frame+3))),
            boundary="Saved chain differences identify direct replacement versus contextual change; visual cause/correct ball location remains unverified.")

    recovered = [describe(matches[1][e], e) for e in differences["recovered_event_ids"]]
    lost = [describe(matches[0][e], e) for e in differences["lost_event_ids"]]
    recovery_by_id = {r["event_id"]:r for r in recovered}
    loss_by_id = {r["event_id"]:r for r in lost}
    # These are post-result diagnostic examples, not new rules or a selection set.
    fp_example = next(p for p in differences["new_fp_predictions"]
                      if p["clip_id"] == "06_004" and p["native_frame_id"] == 3)
    visual_cases = [recovery_by_id["REUSE_05_001_E0038_B20"],
                    recovery_by_id["REUSE_00_001_E0001_B01"],
                    loss_by_id["REUSE_18_001_E0001_B01"], describe(fp_example)]
    frame_key = lambda p:(p["clip_id"],p["native_frame_id"],p["pts_seconds"])
    fps = [{frame_key(p):p for p in score["event_outcomes"] if p["assessment"] == "fp_in_evaluable_range"}
           for score in (control,candidate)]
    temporal_new = fps[1].keys()-fps[0].keys()
    temporal_removed = fps[0].keys()-fps[1].keys()
    macro = [sum(r[k]["f1"] for r in report["source_differences"])/10 for k in ("control","candidate")]
    review = dict(schema="channel_fallback_post_result_review.v1", no_new_forward=True,
        no_new_scoring=True, no_threshold_or_strategy_change=True,
        source_macro=dict(control=macro[0],candidate=macro[1],delta=macro[1]-macro[0],
            improved=sum(r["delta"]["f1"]>0 for r in report["source_differences"]),
            degraded=sum(r["delta"]["f1"]<0 for r in report["source_differences"]),
            equal=sum(r["delta"]["f1"]==0 for r in report["source_differences"])),
        recovered_categories=dict(Counter(r["change_category"] for r in recovered)),
        lost_categories=dict(Counter(r["change_category"] for r in lost)),
        lost_origin_counts=dict(Counter(r["inspected_prediction"]["selected_model"] for r in lost)),
        lost_origin_label_map=dict(old="dense expert", window="window expert", masked_gap_v001="masked gap addition"),
        confirmed_gap_gate_loss=dict(event_id="REUSE_18_001_E0001_B01",
            old_candidate="18_001:gap:60:62", frame_id=61,
            observation_change="low ch1 .70947265625 replaced by ch2 .86669921875",
            original_gap_proposal_present=True, new_gap_proposal_absent=True,
            new_dense_candidate_present=True, new_final_event_within_five_frames=False,
            boundary="This explains one of ten lost temporal events; it does not establish the replacement ball coordinate is false or explain the other nine losses."),
        recovered=recovered, lost=lost, visual_cases=visual_cases,
        temporal_fp_difference=dict(new_count=len(temporal_new), removed_count=len(temporal_removed),
            new_direct_replaced_center=sum(p["native_frame_id"] in replacements[p["clip_id"]] for k,p in fps[1].items() if k in temporal_new),
            identity="clip_id/native_frame/PTS; unlike complete prediction identity, XY-only change is not a new temporal FP",
            new_predictions=[fps[1][k] for k in sorted(temporal_new)],
            removed_predictions=[fps[0][k] for k in sorted(temporal_removed)]),
        known_candidate_gap_cases=dict(
            REUSE_00_006_E0001_B01=recovery_by_id["REUSE_00_006_E0001_B01"],
            REUSE_18_006_E0006_B04=dict(control_matched="REUSE_18_006_E0006_B04" in matches[0],
                candidate_matched="REUSE_18_006_E0006_B04" in matches[1])),
        recommendation="Retain as a small positive complete-chain research candidate. Do not adopt from 531 availability gains: 16 recovered versus 10 lost and source degradation require visual mechanism checks and later runtime/XY validation. Do not launch a threshold sweep.",
        result_sha256=hashlib.sha256((EXP / "analysis/channel_fallback_result_v001.json").read_bytes()).hexdigest())
    path = EXP / "analysis/channel_fallback_review_v001.json"
    path.write_text(json.dumps(review, ensure_ascii=False, indent=2, allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:review[k] for k in ("source_macro","recovered_categories","lost_categories")},ensure_ascii=False))
    print(json.dumps(dict(new_temporal_fp=len(temporal_new),removed_temporal_fp=len(temporal_removed),
                         visual_cases=[(r["video_id"],r["inspected_prediction"]["native_frame_id"]) for r in visual_cases])))


if __name__ == "__main__":
    main()
