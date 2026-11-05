"""Attribute existing union output changes; no fitting, inference or re-scoring."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261104_event_presence_location"
OLD = ROOT / "experiments/20261104_event_decision_rebuild"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
EPS = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row.get("clip_id", row.get("video_id")), row.get("native_frame_id", row.get("native_frame"))


def margin(p):
    return math.log(max(p[0], 1e-30)) - math.log(max(p[1], p[2], 1e-30))


def distribution(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return dict(count=0)
    return dict(count=len(values), minimum=values[0], median=statistics.median(values), maximum=values[-1])


def execute(output):
    paths = dict(protocol=EXP / "protocol.json",
        union=PARENT / "runs/complete_union_v001/strict.json",
        window=PARENT / "runs/lofo_v001/evaluation/window_events/strict.json",
        old=OLD / "runs/lofo_v001/evaluation/full_pool/strict.json",
        window_probabilities=PARENT / "runs/lofo_v001/oof_window_presence.jsonl",
        location=PARENT / "runs/lofo_v001/oof_candidate_location.jsonl",
        old_probabilities=OLD / "runs/lofo_v001/oof_predictions.jsonl",
        windows=PARENT / "runs/dataset_v001/windows.json",
        lost_diagnosis=PARENT / "analysis/lost_event_diagnosis_v001.json",
        index=OLD / "runs/dataset_v002/index.jsonl",
        timeline=RESERVOIR / "training/timeline.json",
        observations=RESERVOIR / "runtime/observations.jsonl",
        policy=ROOT / "experiments/20261102_research_foundation/data/development_videos.json")
    protocol = read(paths["protocol"])
    assert not protocol["data"]["protected33_used"]
    results = {name: read(paths[name]) for name in ("union", "window", "old")}
    maps = {name: {key(r): r for r in data["event_outcomes"]} for name, data in results.items()}
    for name in maps:
        assert len(maps[name]) == len(results[name]["event_outcomes"])
    allowed = set(read(paths["policy"])["video_ids"])
    clips = {c["clip_id"]: c for c in read(paths["timeline"])["clips"]}
    assert set(clips) == allowed and len(allowed) == 121
    assert all(k[0] in allowed for data in maps.values() for k in data)
    oldkeys, newkeys = set(maps["window"]), set(maps["union"])
    added, removed, common = newkeys-oldkeys, oldkeys-newkeys, oldkeys&newkeys
    transitions = Counter((maps["window"][k]["assessment"], maps["union"][k]["assessment"]) for k in common)
    recovered = set(results["window"]["missed_event_ids"])-set(results["union"]["missed_event_ids"])
    lost = set(results["union"]["missed_event_ids"])-set(results["window"]["missed_event_ids"])
    fp_state = "fp_in_evaluable_range"
    introduced_fp = {k for k in newkeys if maps["union"][k]["assessment"] == fp_state and
                     (k not in oldkeys or maps["window"][k]["assessment"] != fp_state)}
    removed_fp = {k for k in oldkeys if maps["window"][k]["assessment"] == fp_state and
                  (k not in newkeys or maps["union"][k]["assessment"] != fp_state)}
    counts = dict(added_frames=len(added), removed_frames=len(removed), common_frames=len(common),
        added_outcomes=dict(Counter(maps["union"][k]["assessment"] for k in added)),
        removed_outcomes=dict(Counter(maps["window"][k]["assessment"] for k in removed)),
        common_outcome_transitions={"->".join(k): v for k, v in sorted(transitions.items())},
        recovered_events=len(recovered), lost_events=len(lost),
        introduced_false_positive_frames=len(introduced_fp), removed_false_positive_frames=len(removed_fp),
        net_false_positives=len(introduced_fp)-len(removed_fp))
    assert (len(added), len(removed), len(recovered), len(lost)) == (117, 5, 51, 0)
    assert counts["net_false_positives"] == 46
    for state, field in (("tp", "tp"), (fp_state, "fp")):
        delta = (sum(maps["union"][k]["assessment"] == state for k in added)
                 - sum(maps["window"][k]["assessment"] == state for k in removed)
                 + sum(n * ((b == state) - (a == state)) for (a, b), n in transitions.items()))
        assert delta == results["union"]["metrics_on_evaluable_regions"][field]-results["window"]["metrics_on_evaluable_regions"][field]
    print(json.dumps({"reconciled_counts": counts}), flush=True)

    index, old_probabilities = lines(paths["index"]), lines(paths["old_probabilities"])
    windows, presence, locations = read(paths["windows"]), lines(paths["window_probabilities"]), lines(paths["location"])
    assert len(index) == len(old_probabilities) == len(windows) == len(presence) == len(locations) == 8466
    index_by_key, windows_by_row = {}, defaultdict(list)
    for i, (row, p, loc) in enumerate(zip(index, old_probabilities, locations)):
        assert row["row_index"] == p["row_index"] == loc["row_index"] == i
        assert row["candidate_id"] == p["candidate_id"] == loc["candidate_id"]
        assert row["video_id"] in allowed
        index_by_key[key(row)] = row
    for w, p in zip(windows, presence):
        assert w["window_id"] == p["window_id"] and w["window_index"] == p["window_index"]
        chosen = min(w["member_rows"], key=lambda r: (-locations[r]["location_logits"][0], index[r]["native_frame"]))
        enriched = {**w, "probabilities": p["probabilities"], "chosen_row": chosen,
                    "table_gate": p["probabilities"][0] > max(p["probabilities"][1:])}
        for row_index in w["member_rows"]:
            windows_by_row[row_index].append(enriched)
    observations = defaultdict(dict)
    for o in lines(paths["observations"]):
        assert o["video_id"] in allowed
        if not o["center_is_padding"]:
            observations[o["video_id"]][o["native_frame"]] = o
    event_map = {e["event_id"]: {**e, "video_id": cid} for cid, c in clips.items() for e in c["events"]}
    eligible = set(results["union"]["matching"]["adjacency"])
    match_by_prediction = {p["prediction_id"]: p["event_id"] for p in results["union"]["matching"]["pairs"]}
    union_match_by_event = {eid: next(r for r in results["union"]["event_outcomes"] if r["prediction_id"] == pid)
                            for pid, eid in match_by_prediction.items()}
    lost_diagnoses = {r["event_id"]: r for r in read(paths["lost_diagnosis"])["lost_events"]}

    def obs_status(o):
        if o is None:
            return "no_observation"
        if o["detection"] is None:
            return "missing"
        return "reliable" if o["detection"]["conf"] >= .75 else "low_confidence"

    def frame_evidence(identity):
        vid, frame = identity
        candidate = index_by_key[identity]
        r = candidate["row_index"]
        relevant = windows_by_row[r]
        best = max(relevant, key=lambda w: margin(w["probabilities"]))
        exact = next(w for w in relevant if w["center_row_index"] == r)
        passed = [w for w in relevant if w["table_gate"]]
        proposing = [w for w in passed if w["chosen_row"] == r]
        if identity in maps["window"]:
            reason = "window_already_output"
        elif not passed:
            reason = "presence_rejected_" + ("background" if best["probabilities"][2] >= best["probabilities"][1] else "racket")
        elif not proposing:
            reason = "location_selects_another_frame"
        else:
            reason = "final_time_conflict"
        t = candidate["native_pts_seconds"]
        pts = clips[vid]["pts_seconds"]
        local_frames = [i for i, x in enumerate(pts) if abs(x-t) <= .08+EPS]
        local = [observations[vid].get(i) for i in local_frames]
        o = observations[vid].get(frame)
        native_gaps = [pts[b]-pts[a] for a, b in zip(local_frames, local_frames[1:])]
        def compact_window(w):
            return dict(window_id=w["window_id"], probabilities=w["probabilities"],
                        span_ms=1000*(w["end_time"]-w["start_time"]),
                        member_frames=[index[i]["native_frame"] for i in w["member_rows"]],
                        selected_frame=index[w["chosen_row"]]["native_frame"])
        return dict(video_id=vid, frame_id=frame, pts_seconds=t, family=clips[vid]["camera_family"],
            sources=candidate["sources"], old_probabilities=old_probabilities[r]["probabilities"],
            old_table_log_margin=margin(old_probabilities[r]["probabilities"]),
            window_absence_reason=reason, relevant_windows=len(relevant), table_gate_windows=len(passed),
            table_gate_windows_proposing_this_frame=len(proposing),
            exact_center_window=compact_window(exact), best_table_margin_window=compact_window(best),
            maximum_window_span_ms=max(1000*(w["end_time"]-w["start_time"]) for w in relevant),
            center_observation_status=obs_status(o), center_confidence=None if o is None or o["detection"] is None else o["detection"]["conf"],
            native_80ms_observation_statuses=dict(Counter(obs_status(x) for x in local)),
            native_80ms_has_reliability_break=any(obs_status(x) != "reliable" for x in local) or any(g > .08+EPS for g in native_gaps),
            old_output_assessment=maps["old"].get(identity, {}).get("assessment"),
            prior_window_assessment=maps["window"].get(identity, {}).get("assessment"),
            union_assessment=maps["union"][identity]["assessment"],
            selected_model=maps["union"][identity].get("selected_model"))

    def false_positive(identity):
        row = frame_evidence(identity)
        vid, f = identity
        t = row["pts_seconds"]
        events = clips[vid]["events"]
        racket = [e["event_id"] for e in events if e["kind"] == "racket_hit" and e["frame_interval"][0] <= f <= e["frame_interval"][1]]
        in_table = [e["event_id"] for e in events if e["event_id"] in eligible and e["frame_interval"][0] <= f <= e["frame_interval"][1]]
        near = []
        for e in events:
            if e["event_id"] not in eligible:
                continue
            lo, hi = e["pts_interval_seconds"]
            signed = t-lo if t < lo else t-hi if t > hi else 0.
            if abs(signed) <= .04+EPS:
                near.append(dict(event_id=e["event_id"], signed_distance_ms=1000*signed,
                                 matched_by_union=e["event_id"] in union_match_by_event))
        near.sort(key=lambda r: (abs(r["signed_distance_ms"]), r["event_id"]))
        if racket:
            category = "overlaps_labeled_racket"
        elif in_table:
            category = "duplicate_inside_table_interval"
        elif near:
            category = "near_table_interval_early" if near[0]["signed_distance_ms"] < 0 else "near_table_interval_late"
        else:
            category = "remaining_evaluable_background"
        row.update(category=category, racket_event_ids=racket, containing_table_event_ids=in_table, near_table_events=near,
                   evidence_semantics="Label/trajectory diagnostic only; not independently verified visual cause")
        return row

    fp_rows = [false_positive(k) for k in sorted(introduced_fp)]
    recovered_rows = []
    for eid in sorted(recovered):
        matched = union_match_by_event[eid]
        row = frame_evidence(key(matched))
        e = event_map[eid]
        prior = lost_diagnoses.get(eid)
        row.update(event_id=eid, event_frame_interval=e["frame_interval"], event_pts_interval=e["pts_interval_seconds"],
                   prior_event_diagnosis=None if prior is None else {k: prior[k] for k in (
                       "reason", "legal_positive_windows", "full_interval_windows", "reliable_segment_spans_entire_interval", "raw_interval_statuses")})
        recovered_rows.append(row)
    added_rows = [dict(video_id=k[0], frame_id=k[1], union_assessment=maps["union"][k]["assessment"],
                       old_assessment=maps["old"].get(k, {}).get("assessment")) for k in sorted(added)]
    removed_rows = [dict(video_id=k[0], frame_id=k[1], window_assessment=maps["window"][k]["assessment"]) for k in sorted(removed)]
    transition_rows = [dict(video_id=k[0], frame_id=k[1], before=maps["window"][k]["assessment"], after=maps["union"][k]["assessment"])
                       for k in sorted(common) if maps["window"][k]["assessment"] != maps["union"][k]["assessment"]]

    def summarize(rows):
        return dict(count=len(rows), families=dict(Counter(r["family"] for r in rows)),
            categories=dict(Counter(r.get("category", "recovered_table") for r in rows)),
            window_absence_reasons=dict(Counter(r["window_absence_reason"] for r in rows)),
            old_output_assessments=dict(Counter(str(r["old_output_assessment"]) for r in rows)),
            old_winning_classes=dict(Counter(("table", "racket", "background")[max(range(3), key=lambda k:r["old_probabilities"][k])] for r in rows)),
            center_window_winning_classes=dict(Counter(("table", "racket", "background")[max(range(3), key=lambda k:r["exact_center_window"]["probabilities"][k])] for r in rows)),
            best_support_window_winning_classes=dict(Counter(("table", "racket", "background")[max(range(3), key=lambda k:r["best_table_margin_window"]["probabilities"][k])] for r in rows)),
            native_80ms_reliability_break_count=sum(r["native_80ms_has_reliability_break"] for r in rows),
            full_160ms_support_window_count=sum(r["maximum_window_span_ms"] >= 160-1e-6 for r in rows),
            old_table_log_margin=distribution(r["old_table_log_margin"] for r in rows),
            best_support_table_log_margin=distribution(margin(r["best_table_margin_window"]["probabilities"]) for r in rows),
            center_detection_confidence=distribution(r["center_confidence"] for r in rows),
            maximum_window_span_ms=distribution(r["maximum_window_span_ms"] for r in rows))

    details = dict(added=added_rows, removed=removed_rows, common_outcome_changes=transition_rows,
                   introduced_fp=fp_rows, recovered_events=recovered_rows,
                   removed_fp=[dict(video_id=k[0], frame_id=k[1], new_assessment=maps["union"].get(k, {}).get("assessment")) for k in sorted(removed_fp)])
    save(output / "changes.json", details)
    representatives = {category: [dict(video_id=r["video_id"], frame_id=r["frame_id"], category=category)
                                 for r in fp_rows if r["category"] == category][:2]
                       for category in sorted({r["category"] for r in fp_rows})}
    representatives["recovered_table"] = [dict(video_id=r["video_id"], frame_id=r["frame_id"], event_id=r["event_id"])
                                          for r in recovered_rows[:4]]
    save(output / "representative_queue.json", representatives)
    report = dict(schema="fixed_union_change_diagnosis.v1", completed=True,
        generated_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, counts=counts,
        unchanged_saved_metrics={n: r["metrics_on_evaluable_regions"] for n,r in results.items()},
        introduced_fp=summarize(fp_rows), recovered_events=summarize(recovered_rows),
        fp_by_category={c:summarize([r for r in fp_rows if r["category"]==c]) for c in sorted({r["category"] for r in fp_rows})},
        recovered_prior_event_reasons=dict(Counter(r["prior_event_diagnosis"]["reason"] if r["prior_event_diagnosis"] else "not_in_prior52lost" for r in recovered_rows)),
        recovered_legal_positive_windows=sum(bool(r["prior_event_diagnosis"] and r["prior_event_diagnosis"]["legal_positive_windows"]) for r in recovered_rows),
        recovered_full_reliable_interval=sum(bool(r["prior_event_diagnosis"] and r["prior_event_diagnosis"]["reliable_segment_spans_entire_interval"]) for r in recovered_rows),
        representative_selection="First two lexical FP identities per category and first four recovered events; a queue only, no visual adjudication performed",
        representative_queue=representatives,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths.values()},
        source_sha256=sha(Path(__file__)), changes_sha256=sha(output / "changes.json"),
        new_training=0, new_model_calls=0, new_scoring=0, variants_evaluated=0, public15_used=False, protected33_used=False, ssh_calls=0,
        limits=["Net46FP is reconciled from added/removed/common matching outcomes, not assumed to equal added frames",
                "Categories are relative to existing labels and observed trajectories, not independent visual truth",
                "Presence probabilities across heads are uncalibrated; summaries do not establish a useful threshold",
                "No fusion classifier was fitted or selected; any learned fusion requires outer-source-safe training and validation",
                "Representative queue has not been visually reviewed and must not be reported as such"])
    save(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/diagnosis_v001")
    parser.add_argument("--summary", type=Path, default=EXP / "analysis/diagnosis_v001.json")
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Use a new output; preserve earlier diagnosis")
    args.output.mkdir(parents=True)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=1, task="union_diagnosis")
    save(args.output / "run_status.json", status)
    (args.output / "pid.txt").write_text(str(os.getpid())+"\n", encoding="ascii")
    try:
        report = execute(args.output)
        save(args.summary, report)
        status.update(completed=True, exit_code=0)
        message = json.dumps({k:report[k] for k in ("counts", "introduced_fp", "recovered_events", "recovered_prior_event_reasons")}, ensure_ascii=False)
        (args.output / "console.log").write_text(message+"\n", encoding="utf-8")
        print(message, flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        (args.output / "console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="ascii")


if __name__ == "__main__":
    main()
