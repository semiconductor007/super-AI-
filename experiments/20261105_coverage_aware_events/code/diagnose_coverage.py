"""One fixed diagnosis from saved observations, supervision and strict matching."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/coverage_diagnosis_v001"
EPS = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    RUN.mkdir(parents=True, exist_ok=False)
    (EXP / "analysis").mkdir(exist_ok=True)
    started, tick = datetime.now(timezone.utc).isoformat(), time.perf_counter()
    parent = ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002"
    window = ROOT / "experiments/20261104_event_presence_location"
    reservoir = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
    evaluation = ROOT / "experiments/20261105_disagreement_fusion/runs/fusion_lofo_v001/evaluation"
    paths = dict(policy=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        timeline=reservoir / "training/timeline.json", observations=reservoir / "runtime/observations.jsonl",
        index=parent / "index.jsonl", local_supervision=parent / "supervision.json",
        windows=window / "runs/dataset_v001/windows.json", window_supervision=window / "runs/dataset_v001/supervision.json",
        old_loss=window / "analysis/lost_event_diagnosis_v001.json",
        candidate_source=ROOT / "experiments/20261104_event_decision_rebuild/versions/v001/participant/pingpang/participant/event_decision_v001/candidates.py",
        window_label_source=window / "code/build_window_dataset.py")
    arms = ("previous_complete_2d", "window", "union", "residual_fusion")
    paths.update({arm: evaluation / arm / "strict.json" for arm in arms})
    provenance = dict(started_utc=started, pid=os.getpid(), command=sys.argv,
        source_sha256=sha(Path(__file__)), input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in paths.values()},
        fixed_scope="28 no-candidate table events;133 no-positive-window table events;16 family10 original old-to-window lost hits",
        reliable_confidence=0.75, maximum_connected_gap_seconds=0.08,
        new_training=0, new_model_calls=0, new_scoring=0, protected33_used=False, public15_used=False, ssh=False)
    save(RUN / "provenance.json", provenance)
    allowed = set(read(paths["policy"])["video_ids"])
    clips = {c["clip_id"]: c for c in read(paths["timeline"])["clips"]}
    assert len(allowed) == 121 and set(clips) == allowed
    results = {arm: read(paths[arm]) for arm in arms}
    eligible = set(results["previous_complete_2d"]["matching"]["adjacency"])
    assert len(eligible) == 680
    assert all(set(result["matching"]["adjacency"]) == eligible for result in results.values())
    hits = {arm: {pair["event_id"] for pair in result["matching"]["pairs"]} for arm, result in results.items()}
    events = {e["event_id"]: dict(e, video_id=c["clip_id"], family=c["camera_family"])
              for c in clips.values() for e in c["events"] if e["event_id"] in eligible}
    assert set(events) == eligible
    index, windows = lines(paths["index"]), read(paths["windows"])
    assert len(index) == len(windows) == 8466
    by_video, window_video, observations = defaultdict(list), defaultdict(list), defaultdict(dict)
    for i, row in enumerate(index):
        assert row["video_id"] in allowed and row["row_index"] == i
        by_video[row["video_id"]].append(row)
    for row in windows:
        assert row["video_id"] in allowed
        window_video[row["video_id"]].append(row)
    for row in lines(paths["observations"]):
        assert row["video_id"] in allowed
        if not row["center_is_padding"]:
            observations[row["video_id"]][row["native_frame"]] = row
    local, win_super = read(paths["local_supervision"]), read(paths["window_supervision"])
    bags = {e["event_id"]: e for e in local["bags"]}
    local_excluded = {e["event_id"]: e["reason"] for e in local["excluded_events"] + local["unrepresented_events"]}
    positive = {e["event_id"]: e["positive_window_indices"] for e in win_super["events"]}
    excluded_windows = {w["window_index"]: w["reason"] for w in win_super["excluded_windows"]}
    background = set(win_super["background_windows"])
    no_candidate = {eid for eid, e in events.items() if not any(e["frame_interval"][0] <= r["native_frame"] <= e["frame_interval"][1] for r in by_video[e["video_id"]])}
    no_window = eligible - set(positive)
    original_loss = read(paths["old_loss"])
    family10_rows = {row["event_id"]: row for row in original_loss["family10_events"] if row["old_hit"] and not row["new_hit"]}
    assert len(no_candidate) == 28 and len(no_window) == 133 and len(family10_rows) == 16
    target_ids = no_candidate | no_window | set(family10_rows)

    segments, segment_by_frame = {}, {}
    for vid, raw in observations.items():
        segs, frame_segments, previous = [], {}, None
        for frame, obs in sorted(raw.items()):
            detection = obs["detection"]
            if detection is None or detection["conf"] < .75:
                previous = None
                continue
            if previous is None or frame != previous + 1 or obs["native_pts_seconds"] - raw[previous]["native_pts_seconds"] > .08 + EPS:
                segs.append([])
            segs[-1].append(frame)
            frame_segments[frame] = len(segs) - 1
            previous = frame
        segments[vid], segment_by_frame[vid] = segs, frame_segments

    details = []
    for eid in sorted(target_ids):
        event = events[eid]
        vid, (a, b), (lo, hi) = event["video_id"], event["frame_interval"], event["pts_interval_seconds"]
        raw = observations[vid]
        observed = []
        for frame in range(a, b + 1):
            obs = raw.get(frame)
            detection = obs["detection"] if obs else None
            status = "no_center_observation" if obs is None else "no_detection" if detection is None else "low_confidence" if detection["conf"] < .75 else "reliable"
            observed.append(dict(frame=frame, pts=clips[vid]["pts_seconds"][frame], status=status,
                confidence=detection["conf"] if detection else None))
        candidates = [row for row in by_video[vid] if a <= row["native_frame"] <= b]
        true_rows = {row["row_index"] for row in candidates}
        relevant = [w for w in window_video[vid] if true_rows.intersection(w["member_rows"])]
        full = [w for w in relevant if w["start_time"] <= lo + EPS and w["end_time"] >= hi - EPS]
        reliable = [row["frame"] for row in observed if row["status"] == "reliable"]
        low = [row["frame"] for row in observed if row["status"] == "low_confidence"]
        spanning = [s for s in segments[vid] if clips[vid]["pts_seconds"][s[0]] <= lo + EPS and clips[vid]["pts_seconds"][s[-1]] >= hi - EPS]
        anchor_frames = [row["native_frame"] for row in by_video[vid] if set(row["sources"]) & {"p1_precooldown", "e03_R12"}]
        anchor_distances = []
        for frame in reliable:
            same = [anchor for anchor in anchor_frames if segment_by_frame[vid].get(anchor) == segment_by_frame[vid][frame]]
            anchor_distances.append(dict(frame=frame, reliable_segment_length=len(segments[vid][segment_by_frame[vid][frame]]),
                nearest_same_segment_anchor_seconds=min((abs(raw[anchor]["native_pts_seconds"] - raw[frame]["native_pts_seconds"]) for anchor in same), default=None)))
        if not candidates:
            mechanism = "reliable_observation_not_nominated" if reliable else "low_confidence_observation_only" if low else "no_detector_observation"
        elif eid not in positive:
            mechanism = "candidate_context_or_supervision_excluded"
        elif eid in family10_rows:
            mechanism = "legal_window_information_present_but_B_rejected_background"
        else:
            mechanism = "candidate_and_legal_window_present"
        if not candidates:
            exclusion = mechanism
        elif eid in positive:
            exclusion = "legal_positive_window_available"
        elif not spanning:
            exclusion = "reliable_segment_does_not_span_label_interval"
        elif not full:
            exclusion = "reliable_segment_exists_but_no_candidate_window_spans_interval"
        else:
            exclusion = "full_window_present_but_label_safety_excludes"
        details.append(dict(event_id=eid, video_id=vid, family=event["family"]
            ,frame_interval=[a,b], pts_interval_seconds=[lo,hi], mechanism=mechanism, coverage_exclusion=exclusion,
            target_groups=[name for name, ids in (("no_candidate28", no_candidate), ("no_positive_window133", no_window), ("family10_old_lost16", set(family10_rows))) if eid in ids],
            hits={arm: eid in ids for arm, ids in hits.items()}, raw_interval=observed,
            candidate_frames=[r["native_frame"] for r in candidates], reliable_raw_frames=reliable,
            low_confidence_raw_frames=low, reliable_observation_anchor_context=anchor_distances,
            local_bag_present=eid in bags, local_exclusion=local_excluded.get(eid),
            legal_positive_windows=len(positive.get(eid, [])), relevant_windows=len(relevant), full_interval_windows=len(full),
            reliable_segment_spans_interval=bool(spanning),
            relevant_window_exclusion_reasons=dict(Counter(excluded_windows.get(w["window_index"], "background" if w["window_index"] in background else "positive") for w in relevant)),
            full_window_exclusion_reasons=dict(Counter(excluded_windows.get(w["window_index"], "positive") for w in full)),
            original_B_stage=family10_rows[eid]["reason"] if eid in family10_rows else None))

    def summary(ids):
        rows = [row for row in details if row["event_id"] in ids]
        return dict(events=len(rows), mechanisms=dict(Counter(r["mechanism"] for r in rows)),
            coverage_exclusions=dict(Counter(r["coverage_exclusion"] for r in rows)),
            matched={arm: sum(r["hits"][arm] for r in rows) for arm in arms},
            local_bag_events=sum(r["local_bag_present"] for r in rows),
            local_exclusions=dict(Counter(r["local_exclusion"] for r in rows if r["local_exclusion"])),
            events_with_reliable_raw_point=sum(bool(r["reliable_raw_frames"]) for r in rows),
            events_with_any_raw_detection=sum(bool(r["reliable_raw_frames"] or r["low_confidence_raw_frames"]) for r in rows),
            reliable_raw_frames=sum(len(r["reliable_raw_frames"]) for r in rows),
            full_window_exclusion_event_counts={reason: sum(reason in r["full_window_exclusion_reasons"] for r in rows)
                for reason in sorted({reason for r in rows for reason in r["full_window_exclusion_reasons"]})})
    report = dict(schema="coverage_aware_event_mechanisms.v1", provenance=provenance,
        all_eligible_events=680, unchanged_candidates=8466, diagnosed_unique_events=len(details),
        no_candidate28=summary(no_candidate), no_positive_window133=summary(no_window), family10_old_lost16=summary(set(family10_rows)),
        no_positive_window_by_family={family: summary({eid for eid in no_window if events[eid]["family"] == family}) for family in sorted({events[eid]["family"] for eid in no_window})},
        limitations=["Candidate coverage is an observable availability bound, not demonstrated TP recovery or correct ball coordinates.",
            "Reliable means detector confidence at least0.75 under the existing convention, not expert-confirmed ball identity.",
            "Excluded supervision stays excluded; no ambiguous/multi-contact or unknown span is relabeled.",
            "Counts reuse saved strict matching; no scoring/rematching, model forward, new candidate creation or threshold trial.",
            "Mechanisms describe observation/selection availability and saved B states, not proof of learned training causation."],
        event_details=details)
    ended = datetime.now(timezone.utc).isoformat()
    status = dict(completed=True, exit_code=0, started_utc=started, ended_utc=ended, elapsed_seconds=time.perf_counter()-tick,
        pid=os.getpid(), new_training=0, new_model_calls=0, new_scoring=0)
    report["run_status"] = status
    save(RUN / "report.json", report)
    save(EXP / "analysis/coverage_diagnosis_v001.json", report)
    save(RUN / "run_status.json", status)
    save(RUN / "exit_code.json", {"exit_code":0})
    console = json.dumps({key:report[key] for key in ("diagnosed_unique_events", "no_candidate28", "no_positive_window133", "family10_old_lost16", "no_positive_window_by_family")}, ensure_ascii=False, indent=2)
    (RUN / "stdout.log").write_text(console + "\n", encoding="utf-8")
    print(console)


def observation_inventory():
    """Count all121 reliable frames without event labels; annotate existing28 diagnosis separately."""
    target = EXP / "analysis/coverage_diagnosis_v001.json"
    report = read(target)
    index_path = ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002/index.jsonl"
    obs_path = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/observations.jsonl"
    policy_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(read(policy_path)["video_ids"])
    old, reliable, all_observed = defaultdict(set), defaultdict(set), defaultdict(set)
    for row in lines(index_path):
        assert row["video_id"] in allowed
        old[row["video_id"]].add(row["native_frame"])
    invalid_high_confidence = 0
    for row in lines(obs_path):
        vid = row["video_id"]
        assert vid in allowed
        if row["center_is_padding"]:
            continue
        frame, detection = row["native_frame"], row["detection"]
        all_observed[vid].add(frame)
        if detection is None or detection["conf"] < .75:
            continue
        valid = (all(math.isfinite(detection[k]) for k in ("x", "y", "conf")) and
                 0 <= detection["x"] < row["width"] and 0 <= detection["y"] < row["height"])
        if valid:
            reliable[vid].add(frame)
        else:
            invalid_high_confidence += 1
    rows = [dict(video_id=vid, native_observation_centers=len(all_observed[vid]),
        existing_candidates=len(old[vid]), reliable_valid_observation_frames=len(reliable[vid]),
        union_candidates=len(old[vid] | reliable[vid]), newly_available_frames=len(reliable[vid] - old[vid]),
        existing_candidates_outside_reliable=len(old[vid] - reliable[vid])) for vid in sorted(allowed)]
    missing = [r for r in report["event_details"] if "no_candidate28" in r["target_groups"] and r["reliable_raw_frames"]]
    anchor_details = [dict(event_id=r["event_id"], video_id=r["video_id"], family=r["family"],
        raw_frames=r["reliable_observation_anchor_context"]) for r in missing]
    distances = [p["nearest_same_segment_anchor_seconds"] for r in missing for p in r["reliable_observation_anchor_context"]]
    finite = [d for d in distances if d is not None]
    addition = dict(scope="Full121 candidate-size calculation reads no GT or event intervals. Existing18-event anchor-distance explanation is a separate read of the saved diagnosis.",
        executed_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        source_sha256=sha(Path(__file__)), original_analysis_sha256=sha(target),
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (index_path, obs_path, policy_path)},
        videos=len(rows), confidence_minimum=.75, invalid_high_confidence_coordinates=invalid_high_confidence,
        totals={name:sum(r[name] for r in rows) for name in rows[0] if name != "video_id"},
        maxima={name:max(r[name] for r in rows) for name in rows[0] if name != "video_id"},
        per_video=rows,
        existing18_interval_anchor_analysis=dict(events=len(missing), frames=len(distances),
            frames_with_no_anchor_in_same_reliable_segment=sum(d is None for d in distances),
            frames_with_same_segment_anchor=len(finite),
            finite_nearest_distance_seconds_min=min(finite,default=None), finite_nearest_distance_seconds_max=max(finite,default=None),
            events_with_no_same_segment_anchor_for_any_interval_reliable_frame=sum(all(p["nearest_same_segment_anchor_seconds"] is None for p in r["reliable_observation_anchor_context"]) for r in missing),
            details=anchor_details),
        new_training=0, new_model_calls=0, new_scoring=0, new_candidates_materialized=0)
    assert addition["totals"]["existing_candidates"] == 8466
    save(RUN / "observation_inventory.json", addition)
    report["observation_inventory"] = addition
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    summary = {k:v for k,v in addition.items() if k not in ("per_video", "existing18_interval_anchor_analysis", "input_sha256")}
    summary["existing18_interval_anchor_analysis"] = {k:v for k,v in addition["existing18_interval_anchor_analysis"].items() if k != "details"}
    console = json.dumps(summary, ensure_ascii=False, indent=2)
    (RUN / "observation_inventory_stdout.log").write_text(console+"\n", encoding="utf-8")
    print(console)


if __name__ == "__main__":
    observation_inventory() if "--observation-inventory" in sys.argv else main()
