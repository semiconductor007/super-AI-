"""Trace saved JOINT losses through fixed decoding; no fit, forward or scoring."""
from collections import Counter, defaultdict
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
JOINT = ROOT / "experiments/20261105_joint_event_context"
WINDOW = ROOT / "experiments/20261104_event_presence_location"
RUN = JOINT / "runs/lofo_resume_v001"
DATA = JOINT / "runs/dataset_v001"
OUT = EXP / "runs/diagnosis_v001"
SUMMARY = EXP / "analysis/loss_stage_diagnosis_v001.json"
INNER = JOINT / "versions/v001/participant/pingpang/participant"
EPS = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def margin(p):
    return math.log(max(p[0], 1e-30)) - math.log(max(p[1], p[2], 1e-30))


def replay(index, windows, presence, location, allowed):
    """Use the saved runtime selector; retain intermediate states for attribution."""
    from event_window_v001.selection import select_window_events
    by_video, windows_by_video = defaultdict(list), defaultdict(list)
    for r in index:
        by_video[r["video_id"]].append(r)
    for w in windows:
        windows_by_video[w["video_id"]].append(w)
    predictions, trace = [], {}
    for vid in sorted(allowed):
        rows, vid_windows = by_video[vid], windows_by_video[vid]
        local = {r["row_index"]: i for i, r in enumerate(rows)}
        local_rows = [dict(r, row_index=i) for i, r in enumerate(rows)]
        local_windows = [dict(w, center_row_index=local[w["center_row_index"]],
            member_rows=[local[i] for i in w["member_rows"]]) for w in vid_windows]
        selected = select_window_events(local_rows, local_windows,
            presence[[w["window_index"] for w in vid_windows]],
            location[[r["row_index"] for r in rows]], minimum_separation_seconds=.08) if rows else []
        predictions.extend(dict(clip_id=vid, native_frame_id=p["frame_id"], **p) for p in selected)
        traced, winners = [], {}
        for w in vid_windows:
            p = [float(v) for v in presence[w["window_index"]]]
            chosen = min(w["member_rows"], key=lambda i: (-float(location[i][0]), index[i]["native_frame"]))
            candidate = index[chosen]
            item = dict(window=w, probabilities=p, table_gate=p[0] > max(p[1:]),
                chosen_row=chosen, chosen_frame=candidate["native_frame"],
                chosen_pts_seconds=candidate["native_pts_seconds"],
                chosen_location_logit=float(location[chosen][0]), reward=margin(p))
            traced.append(item)
            if item["table_gate"]:
                key = (item["reward"], -int(w["center_frame"]), -int(w["window_index"]))
                previous = winners.get(candidate["native_frame"])
                if previous is None or key > previous["key"]:
                    winners[candidate["native_frame"]] = dict(key=key, item=item)
        premerge_frames = {w["chosen_frame"] for w in traced if w["table_gate"]}
        assert premerge_frames == set(winners), "Same-frame merge must preserve every proposed frame"
        for p in selected:
            winner = winners[p["frame_id"]]["item"]
            assert p["window_id"] == winner["window"]["window_id"]
            assert p["probabilities"] == winner["probabilities"] and p["reward"] == winner["reward"]
        trace[vid] = dict(rows=rows, windows=traced, winners=winners, selected=selected)
    return predictions, trace


def execute():
    paths = dict(protocol=EXP / "diagnosis_protocol_v001.json",
        policy=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        manifest=DATA / "manifest.json", windows=DATA / "windows.json",
        supervision=DATA / "window_supervision.json", local_events=DATA / "events.json",
        index=ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002/index.jsonl",
        timeline=ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json",
        joint_presence=RUN / "oof_presence_probabilities.npy", joint_location=RUN / "oof_location_logits.npy",
        window_presence=WINDOW / "runs/lofo_v001/oof_window_presence.jsonl",
        window_location=WINDOW / "runs/lofo_v001/oof_candidate_location.jsonl",
        changes=RUN / "evaluation/matched_event_changes.json",
        targeted=RUN / "evaluation/targeted_union_changes.json",
        selector=INNER / "event_window_v001/selection.py",
        final_selector=INNER / "event_decision_v001/selection.py")
    for arm in ("window", "union", "joint_events"):
        paths[arm + "_strict"] = RUN / "evaluation" / arm / "strict.json"
        paths[arm + "_predictions"] = RUN / "evaluation" / arm / "predictions.json"
    protocol = read(paths["protocol"])
    assert protocol["targets"] == dict(window_matched_joint_missed=18, union_recovered_vs_window_joint_missed=24)
    assert protocol["training_runs"] == protocol["scoring_runs"] == protocol["model_forward_runs"] == 0
    allowed = set(read(paths["policy"])["video_ids"])
    timeline = read(paths["timeline"])
    clips = {c["clip_id"]: c for c in timeline["clips"]}
    assert len(allowed) == 121 and set(clips) == allowed
    index, windows = lines(paths["index"]), read(paths["windows"])
    manifest = read(paths["manifest"])
    for name in ("index", "windows"):
        assert sha(paths[name]) == manifest[name]["sha256"]
    assert len(index) == len(windows) == 8466
    for i, r in enumerate(index):
        assert r["row_index"] == i and r["video_id"] in allowed
        assert r["native_pts_seconds"] == clips[r["video_id"]]["pts_seconds"][r["native_frame"]]
    for i, w in enumerate(windows):
        assert w["window_index"] == i and w["video_id"] in allowed
        assert all(index[j]["video_id"] == w["video_id"] for j in w["member_rows"])
    supervision = read(paths["supervision"])
    local_events = {e["event_id"]: e for e in read(paths["local_events"])}
    positives = defaultdict(list)
    for p in supervision["positive_windows"]:
        positives[p["window_index"]].append(p)
    backgrounds = set(supervision["background_windows"])
    exclusions = {e["window_index"]: e["reason"] for e in supervision["excluded_windows"]}
    assert set(positives) | backgrounds | set(exclusions) == set(range(len(windows)))
    window_presence, window_location = lines(paths["window_presence"]), lines(paths["window_location"])
    assert len(window_presence) == len(window_location) == len(index)
    for i, (p, loc) in enumerate(zip(window_presence, window_location)):
        assert p["window_index"] == loc["row_index"] == i
        assert p["window_id"] == windows[i]["window_id"] and loc["candidate_id"] == index[i]["candidate_id"]
    arrays = dict(joint_events=(np.load(paths["joint_presence"]), np.load(paths["joint_location"])),
        window=(np.asarray([r["probabilities"] for r in window_presence]),
                np.asarray([r["location_logits"] for r in window_location])))
    for p, loc in arrays.values():
        assert p.shape == (8466, 3) and loc.shape == (8466, 2)
        assert np.isfinite(p).all() and np.isfinite(loc).all()
    sys.path.insert(0, str(INNER))
    traces, replay_checks = {}, {}
    for arm, (p, loc) in arrays.items():
        predictions, traces[arm] = replay(index, windows, p, loc, allowed)
        original = read(paths[arm + "_predictions"])
        assert predictions == original, arm + " must exactly reproduce all saved prediction fields"
        save(OUT / (arm + "_replayed_predictions.json"), predictions)
        replay_checks[arm] = dict(videos=len(allowed), candidates=len(index), windows=len(windows),
            predictions=len(predictions), every_prediction_field_exact=True,
            frame_pts_xy_exact=True, original_prediction_sha256=sha(paths[arm + "_predictions"]))
    strict = {arm: read(paths[arm + "_strict"]) for arm in ("window", "union", "joint_events")}
    for arm, report in strict.items():
        assert all(p["clip_id"] in allowed for p in report["event_outcomes"])
        assert all(p["clip_id"] in allowed for p in read(paths[arm + "_predictions"]))
    misses = {arm: set(r["missed_event_ids"]) for arm, r in strict.items()}
    changes, targeted = read(paths["changes"]), read(paths["targeted"])
    lost_window = set(changes["strict"]["window"]["lost_event_ids"])
    recovered_union = misses["window"] - misses["union"]
    lost_union = set(targeted["lost_recovered_event_ids"])
    assert lost_window == misses["joint_events"] - misses["window"] and len(lost_window) == 18
    assert len(recovered_union) == 51 and lost_union == recovered_union & misses["joint_events"] and len(lost_union) == 24
    assert not lost_window & lost_union
    events = {e["event_id"]: dict(e, video_id=vid, family=c["camera_family"])
        for vid, c in clips.items() for e in c["events"]}
    matching = {}
    for arm, result in strict.items():
        by_id = {p["prediction_id"]: p for p in result["event_outcomes"]}
        matching[arm] = {p["event_id"]: by_id[p["prediction_id"]] for p in result["matching"]["pairs"]}

    def diagnose(eid, arm):
        e = events[eid]
        a, b = e["frame_interval"]
        lo, hi = e["pts_interval_seconds"]
        t = traces[arm][e["video_id"]]
        true_rows = set()
        for r in t["rows"]:
            frame_inside = a <= r["native_frame"] <= b
            time_inside = lo-EPS <= r["native_pts_seconds"] <= hi+EPS
            assert frame_inside == time_inside, "Original frame and PTS intervals must agree"
            if frame_inside:
                true_rows.add(r["row_index"])
        relevant = [w for w in t["windows"] if true_rows.intersection(w["window"]["member_rows"])]
        passed = [w for w in relevant if w["table_gate"]]
        correct = [w for w in passed if w["chosen_row"] in true_rows]
        legal_winners = [w["item"] for w in t["winners"].values() if w["item"]["chosen_row"] in true_rows]
        selected = [p for p in t["selected"] if a <= p["frame_id"] <= b]
        assert {w["chosen_frame"] for w in correct} == {w["chosen_frame"] for w in legal_winners}
        if eid in matching[arm]:
            stage = "matched"
        elif not true_rows:
            stage = "candidate_coverage"
        elif not relevant:
            stage = "window_coverage"
        elif not passed:
            stage = "window_table_presence"
        elif not correct:
            stage = "independent_location"
        elif not legal_winners:
            stage = "same_frame_merge"
        elif not selected:
            stage = "final_80ms_selection"
        else:
            stage = "matching_competition"
        best = max(relevant, key=lambda w: w["reward"], default=None)
        rejected_as = ("background" if best["probabilities"][2] >= best["probabilities"][1] else "racket_hit") if stage == "window_table_presence" else None
        window_details = []
        for w in relevant:
            src = w["window"]
            wi = src["window_index"]
            full = src["start_time"] <= lo+EPS and src["end_time"] >= hi-EPS
            labels = positives.get(wi, [])
            target_label = any(p["event_id"] == eid for p in labels)
            label = ("positive_target_event" if target_label else "positive_other_event" if labels else
                "background" if wi in backgrounds else "excluded:" + exclusions[wi])
            window_details.append(dict(window_index=wi, window_id=src["window_id"],
                bounds_seconds=[src["start_time"], src["end_time"]], segment_id=src["segment_id"],
                member_frames=[index[r]["native_frame"] for r in src["member_rows"]],
                contains_full_GT_interval=full, legal_complete_positive_window=target_label,
                supervision=label, probabilities=w["probabilities"], table_gate=w["table_gate"],
                selected_frame=w["chosen_frame"], selected_pts_seconds=w["chosen_pts_seconds"],
                selected_location_logit=w["chosen_location_logit"], selected_inside_interval=w["chosen_row"] in true_rows,
                reward=w["reward"], wins_same_frame=bool(w["table_gate"] and t["winners"][w["chosen_frame"]]["item"] is w)))
        suppressed = []
        selected_frames = {p["frame_id"] for p in t["selected"]}
        for w in legal_winners:
            if w["chosen_frame"] in selected_frames:
                continue
            conflicts = [dict(frame_id=p["frame_id"], pts_seconds=p["pts_seconds"],
                delta_seconds=p["pts_seconds"]-w["chosen_pts_seconds"], reward=p["reward"], probabilities=p["probabilities"])
                for p in t["selected"] if abs(p["pts_seconds"]-w["chosen_pts_seconds"]) < .08-1e-12]
            suppressed.append(dict(frame_id=w["chosen_frame"], pts_seconds=w["chosen_pts_seconds"],
                reward=w["reward"], window_id=w["window"]["window_id"], selected_conflicting_neighbors=conflicts))
        return dict(first_failing_stage=stage, best_rejected_class=rejected_as,
            in_interval_candidate_frames=sorted(index[r]["native_frame"] for r in true_rows),
            overlapping_windows=len(relevant), table_presence_windows=len(passed),
            table_windows_selecting_legal_frame=len(correct), merged_legal_frames=len(legal_winners),
            final_legal_predictions=selected, saved_matching_adjacency=strict[arm]["matching"]["adjacency"].get(eid, []),
            full_interval_windows=sum(w["contains_full_GT_interval"] for w in window_details),
            legal_complete_positive_windows=sum(w["legal_complete_positive_window"] for w in window_details),
            overlapping_supervision=dict(Counter(w["supervision"] for w in window_details)),
            same_frame_merge_preserves_legal_frame_set=True, suppressed_legal_frames=suppressed,
            best_presence_window=None if best is None else best["window"]["window_id"], windows=window_details)

    rows = []
    for eid in sorted(lost_window | lost_union):
        e = events[eid]
        joint, window = diagnose(eid, "joint_events"), diagnose(eid, "window")
        assert joint["first_failing_stage"] != "matched"
        if eid in lost_window:
            assert window["first_failing_stage"] == "matched"
        old_arm = "window" if eid in lost_window else "union"
        old_hit = matching[old_arm][eid]
        rows.append(dict(event_id=eid, video_id=e["video_id"], family=e["family"],
            target_group="window_matched_joint_missed" if eid in lost_window else "union_recovered_joint_missed",
            frame_interval=e["frame_interval"], pts_interval_seconds=e["pts_interval_seconds"],
            original_event_authority=e.get("authority"), local_supervision_present=eid in local_events,
            local_only_event=bool(eid in local_events and not local_events[eid]["has_joint_positive_window"]),
            previous_matched_prediction=dict(arm=old_arm, **old_hit), joint=joint, window=window))

    def compact(selected):
        return dict(events=len(selected), first_failing_stage=dict(Counter(r["joint"]["first_failing_stage"] for r in selected)),
            presence_rejected_classes=dict(Counter(r["joint"]["best_rejected_class"] for r in selected if r["joint"]["best_rejected_class"])),
            with_legal_complete_positive_window=sum(bool(r["joint"]["legal_complete_positive_windows"]) for r in selected),
            without_legal_complete_positive_window=sum(not r["joint"]["legal_complete_positive_windows"] for r in selected),
            stage_by_complete_positive_window={str(flag): dict(Counter(r["joint"]["first_failing_stage"] for r in selected
                if bool(r["joint"]["legal_complete_positive_windows"]) == flag)) for flag in (True, False)},
            local_only_events=sum(r["local_only_event"] for r in selected))

    result = dict(schema="joint_loss_stage_diagnosis.v1", generated_utc=datetime.now(timezone.utc).isoformat(),
        protocol_sha256=sha(paths["protocol"]), replay_verification=replay_checks,
        combined=compact(rows), groups={g: compact([r for r in rows if r["target_group"] == g])
            for g in ("window_matched_joint_missed", "union_recovered_joint_missed")},
        by_family={f: compact([r for r in rows if r["family"] == f]) for f in sorted({r["family"] for r in rows})},
        events=rows, inputs={str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in paths.values()},
        source_sha256=sha(Path(__file__)), training_runs=0, scoring_runs=0, model_forward_runs=0,
        public15_used=False, protected33_used=False, ssh=False,
        interpretation=[
            "First failure follows existing fixed decoder states, not inference from final FP/FN and not proven training or visual causation.",
            "A relevant window contains at least one original candidate in the legal frame/PTS interval; it need not contain the whole physical event or have legal complete window supervision.",
            "Per-window original positive/background/exclusion labels and full-interval coverage are retained; exclusion does not mean a background target.",
            "Same-frame merge preserves all proposed frame identities but can change the reward later used by global 80ms weighted selection.",
            "Conflicting selected neighbors document final incompatibility, not an isolated pairwise causal decision; the decoder maximizes a sequence-wide objective.",
            "Original GT intervals are used only for this retrospective diagnosis; no midpoint, new rule, threshold search, event matching or score is computed."])
    save(SUMMARY, result)
    save(OUT / "summary.json", {k: v for k, v in result.items() if k not in ("events", "inputs")})
    print(json.dumps(dict(replay=replay_checks, groups=result["groups"], combined=result["combined"]), ensure_ascii=False), flush=True)


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def main():
    if OUT.exists() or SUMMARY.exists():
        raise FileExistsError("Preserve the existing diagnostic run and use a separately authorized run identifier")
    OUT.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
        command=sys.argv, completed=False, exit_code=None, training_runs=0, scoring_runs=0, model_forward_runs=0)
    save(OUT / "run_status.json", status)
    tick = time.perf_counter()
    code = 1
    with (OUT / "console.log").open("w", encoding="utf-8") as log:
        with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):
            try:
                execute()
                code = 0
                status["completed"] = True
            except BaseException:
                status["error"] = traceback.format_exc()
                traceback.print_exc()
            finally:
                status.update(exit_code=code, ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-tick)
                save(OUT / "run_status.json", status)
                (OUT / "exit_code.txt").write_text(str(code)+"\n", encoding="utf-8")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
