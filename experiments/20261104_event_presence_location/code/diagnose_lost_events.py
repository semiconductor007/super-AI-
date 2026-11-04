"""Read saved OOF scores to attribute lost events; no fit, scoring or tuning."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/lofo_v001"
DATA = EXP / "runs/dataset_v001"
PARENT = ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
EPS = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def main():
    paths = dict(new=RUN/"evaluation/window_events/strict.json",
        old=RUN/"evaluation/previous_complete_2d/strict.json",
        changes=RUN/"evaluation/matched_event_changes.json",
        presence=RUN/"oof_window_presence.jsonl", locations=RUN/"oof_candidate_location.jsonl",
        windows=DATA/"windows.json", supervision=DATA/"supervision.json",
        index=PARENT/"index.jsonl", timeline=RESERVOIR/"training/timeline.json",
        observations=RESERVOIR/"runtime/observations.jsonl",
        policy=ROOT/"experiments/20261102_research_foundation/data/development_videos.json")
    new, old, changes = (read(paths[k]) for k in ("new", "old", "changes"))
    index, windows = lines(paths["index"]), read(paths["windows"])
    presence, location = lines(paths["presence"]), lines(paths["locations"])
    supervision, timeline = read(paths["supervision"]), read(paths["timeline"])
    allowed = set(read(paths["policy"])["video_ids"])
    clips = {c["clip_id"]: c for c in timeline["clips"]}
    assert set(clips) == allowed and len(allowed) == 121
    assert len(index) == len(windows) == len(presence) == len(location) == 8466
    by_video, window_rows = defaultdict(list), defaultdict(list)
    for i, (candidate, loc) in enumerate(zip(index, location)):
        assert candidate["video_id"] in allowed and candidate["row_index"] == loc["row_index"] == i
        assert candidate["candidate_id"] == loc["candidate_id"]
        by_video[candidate["video_id"]].append(candidate)
    for i, (window, p) in enumerate(zip(windows, presence)):
        assert window["window_index"] == p["window_index"] == i and window["window_id"] == p["window_id"]
        probs = p["probabilities"]
        chosen = min(window["member_rows"], key=lambda r: (-location[r]["location_logits"][0], index[r]["native_frame"]))
        window_rows[window["video_id"]].append({**window, "p": probs,
            "table_gate": probs[0] > max(probs[1:]), "chosen_row": chosen})
    observations = defaultdict(dict)
    for o in lines(paths["observations"]):
        assert o["video_id"] in allowed
        if not o["center_is_padding"]:
            observations[o["video_id"]][o["native_frame"]] = o
    events = {e["event_id"]: {**e, "video_id": c["clip_id"], "family": c["camera_family"]}
              for c in clips.values() for e in c["events"]}
    new_missed, old_missed = set(new["missed_event_ids"]), set(old["missed_event_ids"])
    lost_ids = set(changes["lost_event_ids"])
    assert lost_ids == new_missed - old_missed and len(lost_ids) == 52
    positive_by_event = {e["event_id"]: e["positive_window_indices"] for e in supervision["events"]}
    excluded = {w["window_index"]: w["reason"] for w in supervision["excluded_windows"]}
    background = set(supervision["background_windows"])
    output_by_video = defaultdict(list)
    for p in new["event_outcomes"]:
        output_by_video[p["clip_id"]].append(p)

    segments = {}
    for vid, raw in observations.items():
        segs, active, previous = [], None, None
        for f, o in sorted(raw.items()):
            d = o["detection"]
            if d is None or d["conf"] < .75:
                active, previous = None, None
                continue
            if (active is None or f != previous + 1 or
                    o["native_pts_seconds"]-raw[previous]["native_pts_seconds"] > .08+EPS):
                segs.append([])
                active = len(segs)-1
            segs[active].append(f)
            previous = f
        segments[vid] = segs

    def diagnose(eid):
        e = events[eid]
        vid, (a, b), (lo, hi) = e["video_id"], e["frame_interval"], e["pts_interval_seconds"]
        candidates = [r for r in by_video[vid] if a <= r["native_frame"] <= b]
        true_rows = {r["row_index"] for r in candidates}
        relevant = [w for w in window_rows[vid] if true_rows.intersection(w["member_rows"])]
        passed = [w for w in relevant if w["table_gate"]]
        correct = [w for w in passed if w["chosen_row"] in true_rows]
        selected_inside = [p for p in output_by_video[vid] if a <= p["native_frame_id"] <= b]
        if eid not in new_missed:
            reason = "matched"
        elif not candidates:
            reason = "no_candidate"
        elif not passed:
            best = max(relevant, key=lambda w: w["p"][0]-max(w["p"][1:]))
            reason = "presence_rejected_background" if best["p"][2] >= best["p"][1] else "presence_rejected_racket"
        elif not correct:
            reason = "location_chose_outside_interval"
        elif selected_inside:
            reason = "matching_ambiguity"
        else:
            reason = "final_80ms_selection"
        full = [w for w in relevant if w["start_time"] <= lo+EPS and w["end_time"] >= hi-EPS]
        full_segs = [s for s in segments[vid]
            if clips[vid]["pts_seconds"][s[0]] <= lo+EPS and clips[vid]["pts_seconds"][s[-1]] >= hi-EPS]
        local_raw = []
        for f in range(max(0,a-1), min(clips[vid]["frame_count"],b+2)):
            o = observations[vid].get(f)
            d = o["detection"] if o else None
            local_raw.append(dict(frame=f, in_event=a<=f<=b, pts=clips[vid]["pts_seconds"][f],
                status="no_detector_observation" if o is None else "missing" if d is None else
                "low_confidence" if d["conf"]<.75 else "reliable",
                confidence=d["conf"] if d else None))
        raw_inside = [r for r in local_raw if r["in_event"]]
        best = max(relevant, key=lambda w: w["p"][0]-max(w["p"][1:]), default=None)
        chosen_frames = sorted({index[w["chosen_row"]]["native_frame"] for w in passed})
        row = dict(event_id=eid, video_id=vid, family=e["family"], frame_interval=[a,b],
            old_hit=eid not in old_missed, new_hit=eid not in new_missed, reason=reason,
            in_interval_candidate_count=len(candidates), in_interval_frames=[r["native_frame"] for r in candidates],
            relevant_windows=len(relevant), table_presence_windows=len(passed),
            table_windows_selecting_true_interval=len(correct), table_proposed_frames=chosen_frames,
            legal_positive_windows=len(positive_by_event.get(eid,[])),
            full_interval_windows=len(full), reliable_segment_spans_entire_interval=bool(full_segs),
            raw_interval_statuses=dict(Counter(r["status"] for r in raw_inside)),
            relevant_window_supervision= dict(Counter(excluded.get(w["window_index"],
                "background" if w["window_index"] in background else "positive") for w in relevant)),
            full_window_exclusion_reasons=dict(Counter(excluded.get(w["window_index"],"positive") for w in full)),
            relevant_window_span_minmax=[min((w["end_time"]-w["start_time"] for w in relevant),default=0),
                max((w["end_time"]-w["start_time"] for w in relevant),default=0)],
            best_presence_window=None if best is None else dict(window_id=best["window_id"],
                probabilities=best["p"], bounds=[best["start_time"],best["end_time"]],
                member_frames=[index[i]["native_frame"] for i in best["member_rows"]],
                selected_frame=index[best["chosen_row"]]["native_frame"]),
            raw_near_interval=local_raw)
        return row

    lost = [diagnose(eid) for eid in sorted(lost_ids)]
    family10_ids = [eid for eid in new["matching"]["adjacency"] if events[eid]["family"] == "family_10"]
    family10 = [diagnose(eid) for eid in sorted(family10_ids)]
    assert len(family10) == 35

    def compact(rows):
        return dict(events=len(rows), old_hits=sum(r["old_hit"] for r in rows), new_hits=sum(r["new_hit"] for r in rows),
            reasons=dict(Counter(r["reason"] for r in rows)),
            legal_positive_window_events=sum(bool(r["legal_positive_windows"]) for r in rows),
            no_positive_window_events=sum(not r["legal_positive_windows"] for r in rows),
            no_full_interval_window_events=sum(not r["full_interval_windows"] for r in rows),
            no_reliable_segment_spanning_interval=sum(not r["reliable_segment_spans_entire_interval"] for r in rows),
            raw_interval_problem_events=sum(any(k != "reliable" for k in r["raw_interval_statuses"]) for r in rows))

    result = dict(schema="window_event_lost_oof_diagnosis.v1", generated_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv, exit_code=0, scope="Existing121OOF;52lost old hits plus35family10 events only; GT used only for diagnosis, never runtime conditions",
        protected33_used=False, public15_used=False, new_training=0, new_model_calls=0, new_event_scoring=0,
        attribution="Among all windows containing an original in-interval candidate: gate rejection precedes location; if gate passes but no argmax is in interval classify location; otherwise absent final frame is final80ms selection. Same-frame merging cannot erase a proposed frame. This describes fixed score/selection states, not proven training causation.",
        lost_summary=compact(lost), lost_by_family={f:compact([r for r in lost if r["family"]==f]) for f in sorted({r["family"] for r in lost})},
        family10_summary=compact(family10),
        family10_coverage_groups={g:compact([r for r in family10 if bool(r["legal_positive_windows"])==flag]) for g,flag in (("has_positive_window",True),("no_positive_window",False))},
        family10_lost_summary=compact([r for r in family10 if r["event_id"] in lost_ids]),
        lost_events=lost, family10_events=family10,
        inputs={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()},
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    target=EXP/"analysis/lost_event_diagnosis_v001.json"
    if target.exists():
        raise FileExistsError("Preserve previous diagnostic output")
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps({k:result[k] for k in ("lost_summary","lost_by_family","family10_summary","family10_coverage_groups","family10_lost_summary")},ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
