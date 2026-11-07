"""Explain nine saved non-gap losses without neural forward or rescoring.

Only deterministic window membership is reconstructed from the sealed candidate
pools and observations. Missing logits are not invented or re-estimated.
"""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261107_pose_decode_channels"
RUN = PREVIOUS / "runs/channel_fallback_replay_v001"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
PACKAGE = ROOT / "experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang"
INPUTS = set()
SEPARATION = .08


def read(path):
    INPUTS.add(path)
    return json.loads(path.read_text(encoding="utf-8"))


def tiny_event(row):
    keys = ("candidate_id", "frame_id", "pts_seconds", "probabilities", "reward",
            "window_center_frame", "selected_model", "sources")
    return {k:row[k] for k in keys if k in row}


def main():
    review = read(PREVIOUS / "analysis/channel_fallback_review_v001.json")
    losses = [r for r in review["lost"] if r["inspected_prediction"]["selected_model"] != "masked_gap_v001"]
    assert len(losses) == 9
    selected_videos = {r["video_id"] for r in losses}
    videos = {v["clip_id"]:v for v in read(RESERVOIR / "videos.json")["clips"] if v["clip_id"] in selected_videos}
    observations = defaultdict(list)
    obs_path = RESERVOIR / "observations.jsonl"
    INPUTS.add(obs_path)
    with obs_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["video_id"] in selected_videos:
                observations[row["video_id"]].append(row)
    replacement_rows = read(RUN / "replacements.json")
    replacements = {r["video_id"]:{c["native_frame"]:c for c in r["changes"]}
                    for r in replacement_rows if r["video_id"] in selected_videos}
    sys.path.insert(0, str(PACKAGE))
    from participant.event_window_v001.windows import build_windows
    from participant.dense_context_v001.candidates import DENSE_SOURCE
    arms = ("original_ch1", "fixed_channel_fallback")
    saved, window_build_calls = {}, 0
    for vid in sorted(selected_videos):
        for arm in arms:
            pool = read(RUN / arm / vid / "candidate_pool.json")
            experts = read(RUN / arm / vid / "expert_events.json")
            observed = observations[vid]
            if arm == "fixed_channel_fallback":
                observed = [dict(o, detection=replacements[vid][o["native_frame"]]["new"])
                    if o["native_frame"] in replacements[vid] else dict(o) for o in observed]
            parent = [c for c in pool if DENSE_SOURCE not in c["sources"]]
            context = {}
            for kind, candidates in (("dense", pool), ("window", parent)):
                windows = build_windows(videos[vid], observed, candidates)
                window_build_calls += 1
                context[kind] = {w["center_frame"]:dict(center_frame=w["center_frame"],
                    start_time=w["start_time"], end_time=w["end_time"],
                    member_frames=[candidates[i]["native_frame"] for i in w["member_rows"]]) for w in windows}
            saved[(vid,arm)] = dict(pool={c["native_frame"]:c for c in pool},
                parent_frames={c["native_frame"] for c in parent}, experts=experts, context=context)

    def conflicts(events, time):
        return [tiny_event(e) for e in events if abs(e["pts_seconds"]-time) < SEPARATION-1e-12]

    rows = []
    for loss in losses:
        vid = loss["video_id"]
        original_event = loss["inspected_prediction"]
        frame, at = original_event["native_frame_id"], original_event["pts_seconds"]
        start, end = loss["original_label"]["frame_interval"]
        old, new = saved[(vid,arms[0])], saved[(vid,arms[1])]
        origin = "dense" if original_event["selected_model"] == "old" else "window"
        original_origin_event = next(e for e in old["experts"][origin] if e["frame_id"] == frame)
        original_window_center = original_origin_event.get("window_center_frame",frame)
        inside = lambda es:[tiny_event(e) for e in es if start <= e["frame_id"] <= end]
        new_dense_conflicts = conflicts(new["experts"]["dense"], at)
        new_window_conflicts = conflicts(new["experts"]["window"], at)
        new_branch_inside = {k:inside(new["experts"][k]) for k in ("dense","window")}
        if any(new_branch_inside.values()):
            stage, certainty = "final_union_conflict_selection", "confirmed"
            finding = "An expert still emits a frame inside the unchanged GT interval; final union drops it."
        elif origin == "window" and frame not in new["parent_frames"]:
            stage, certainty = "window_candidate_eligibility_removed", "confirmed"
            finding = "Original frame remains in dense pool but has only dense_native_confident origin; the window branch excludes it."
        elif origin == "dense" and not new_dense_conflicts:
            stage, certainty = "dense_classification_rejection", "inferred_from_exact_selection_invariant"
            finding = "Candidate remains but no selected dense event lies within 80 ms. A positive eligible candidate could otherwise be added to the maximum-reward set, so temporal competition cannot explain omission. Its new contact score does not beat both non-contact scores. Numeric logits were not saved."
        elif origin == "window" and not new_window_conflicts:
            stage, certainty = "window_presence_or_location_before_spacing", "inferred_from_exact_selection_invariant"
            finding = "Original candidate remains available and no selected window event conflicts within 80 ms. It must fail to become a positive window winner before spacing (presence rejection or another conditional-location winner); saved outputs cannot distinguish these two."
        else:
            stage, certainty = "dense_rejection_or_within_branch_competition", "unresolved_between_two_mechanisms"
            finding = "A newly replaced neighboring frame is selected inside the 80 ms exclusion interval. Old-frame classification rejection and within-branch competition are both compatible because its new raw probability was not saved."
        probes = {}
        for kind, center in (("dense",frame),("window",original_window_center)):
            before = old["context"][kind].get(center)
            after = new["context"][kind].get(center)
            probes[kind] = dict(original_winning_center=center, before=before, after=after,
                member_or_time_range_changed=before != after)
        # Dense outputs previously inside the GT can be diagnosed without new logits
        # when their omission cannot be caused by a surviving 80 ms competitor.
        supporting_dense = []
        for event in old["experts"]["dense"]:
            f = event["frame_id"]
            if not start <= f <= end:
                continue
            competing = conflicts(new["experts"]["dense"],event["pts_seconds"])
            present = f in new["pool"]
            selected = any(e["frame_id"] == f for e in new["experts"]["dense"])
            supporting_dense.append(dict(original_event=tiny_event(event),candidate_retained=present,
                new_selected=selected,new_selected_conflicts=competing,
                new_classification_rejection_implied=present and not selected and not competing))
        rows.append(dict(event_id=loss["event_id"],video_id=vid,original_frame=frame,
            gt_frame_interval=[start,end],gt_pts_interval=loss["original_label"]["pts_interval_seconds"],
            original_branch=origin,original_selected_event=tiny_event(original_origin_event),
            original_center_unchanged=frame not in replacements[vid],
            candidate_retained=frame in new["pool"],
            old_sources=old["pool"][frame]["sources"],new_sources=new["pool"][frame]["sources"],
            old_window_eligible=frame in old["parent_frames"],new_window_eligible=frame in new["parent_frames"],
            loss_stage=stage,certainty=certainty,finding=finding,
            same_native_clock_and_gt=True,
            context_windows=probes,
            changed_observations_near_original_or_winning_center=[r for f,r in replacements[vid].items()
                if min(abs(r["native_pts_seconds"]-at),abs(r["native_pts_seconds"]-videos[vid]["pts_seconds"][original_window_center])) <= .30+1e-9],
            selected_events_near_original={arm:{k:[tiny_event(e) for e in saved[(vid,arm)]["experts"][k]
                if abs(e["pts_seconds"]-at) <= .30+1e-9] for k in ("dense","window","union")} for arm in arms},
            new_dense_conflicts=new_dense_conflicts,new_window_conflicts=new_window_conflicts,
            old_expert_outputs_inside_gt={k:inside(old["experts"][k]) for k in ("dense","window","union")},
            new_expert_outputs_inside_gt={k:inside(new["experts"][k]) for k in ("dense","window","union")},
            former_dense_hits_inside_gt=supporting_dense))

    source_files=[PACKAGE/"participant"/p for p in (
        "event_window_v001/windows.py","event_window_v001/selection.py",
        "event_decision_v001/selection.py","dense_context_v001/union_runtime.py",
        "dense_context_v001/candidates.py","event_union_v001/runtime.py")]
    INPUTS.update(source_files+[Path(__file__)])
    report=dict(schema="channel_losses_review.v1",completed=True,
        reviewed_utc=datetime.now(timezone.utc).isoformat(),
        scope="Nine saved non-gap losses from the frozen 2026-11-07 comparison; 8 development121 videos only",
        execution=dict(events=9,videos=len(selected_videos),deterministic_window_builds=window_build_calls,
            model_forwards=0,new_scores=0,training=0,media_decodes=0,ssh_connections=0,
            public15=False,protected33=False,new_gt_read=False,
            labels="Unchanged intervals copied from the already saved event review"),
        stage_counts=dict(Counter(r["loss_stage"] for r in rows)),
        common_findings=dict(original_center_coordinates_preserved=sum(r["original_center_unchanged"] for r in rows),
            dense_candidate_retained=sum(r["candidate_retained"] for r in rows),
            original_window_winners_losing_window_eligibility=sum(r["original_branch"]=="window" and not r["new_window_eligible"] for r in rows),
            final_fusion_caused_losses=sum(r["loss_stage"]=="final_union_conflict_selection" for r in rows),
            interpretation="Preserving old reliable observations does not preserve old event decisions: filling gaps changes upstream anchors, sparse-window eligibility, context support and relative event rewards. This is not one common 10-frame/80 ms failure."),
        inference_rule="For the existing maximum-sum positive-reward 80 ms selector, an eligible positive candidate with no selected event within the exclusion interval could be added to improve the optimum. Thus absence without any conflicting survivor rules out spacing as its cause. This localizes dense losses to the class gate, and window losses to presence/location before spacing; it does not reconstruct unsaved numeric logits.",
        limitations=["Per-candidate dense probabilities and all window presence/location logits were not saved in the original replay; no new forward was run to fill that gap.",
            "Deterministic window-range changes are observed input differences, not a quantified causal contribution to model logits.",
            "No raw image reviewed here. Event loss cannot be equated with a wrong replacement ball coordinate.",
            "New candidate competition in 19_005 remains possible, not proven; original-class rejection also fits the saved outputs."],
        event_rows=rows,
        input_source_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(INPUTS)})
    output=EXP/"analysis/channel_losses_review_v001.json"
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(dict(stages=report["stage_counts"],common=report["common_findings"],
        output=str(output),bytes=output.stat().st_size,sha256=hashlib.sha256(output.read_bytes()).hexdigest()),ensure_ascii=False))
    for row in rows:
        print(json.dumps(dict(event=row["event_id"],stage=row["loss_stage"],
            dense_window_changed=row["context_windows"]["dense"]["member_or_time_range_changed"],
            window_context_changed=row["context_windows"]["window"]["member_or_time_range_changed"]),ensure_ascii=False))


if __name__ == "__main__":
    main()
