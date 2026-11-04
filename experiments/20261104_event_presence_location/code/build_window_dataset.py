"""Attach window supervision to the frozen8466 features; no fit or scoring."""
from __future__ import annotations
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
RUNTIME = EXP / "versions/v001/participant/pingpang"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
POLICY = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
CLASSES = {"table_contact": 0, "racket_hit": 1, "background": 2}
CONTACT_KINDS = {"table_contact", "racket_hit", "other_contact", "unknown_contact"}
EPS = 1e-9


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def intersects(start, end, interval):
    return max(start, interval[0]) <= min(end, interval[1]) + EPS


def classify_window(window, clip, index):
    """Full-window coverage and complete event containment precede labeling."""
    start, end = window["start_time"], window["end_time"]
    pts = clip["pts_seconds"]
    # A fractional bound requires the two adjacent observations to be known.
    first = max(0, bisect_right(pts, start + EPS) - 1)
    last = min(len(pts) - 1, bisect_left(pts, end - EPS))
    if any(clip["states"][f] != "evaluable" for f in range(first, last + 1)):
        return "excluded", "window_intersects_unknown"
    if any(start < g.get("pts_interval_seconds", g.get("time_interval_seconds"))[1] - EPS and
           end > g.get("pts_interval_seconds", g.get("time_interval_seconds"))[0] + EPS
           for g in clip.get("unknown_time_gaps", [])):
        return "excluded", "window_crosses_unknown_time_gap"
    resolved = {pid for e in clip["events"] for pid in e.get("corroborates_prior_partial_event_ids", [])}
    if any(e["event_id"] not in resolved and intersects(start, end, e["pts_interval_seconds"])
           for e in clip.get("partial_positive_diagnostics", [])):
        return "excluded", "window_intersects_unresolved_partial"
    contacts = [e for e in clip["events"] if e["kind"] in CONTACT_KINDS and
                intersects(start, end, e["pts_interval_seconds"])]
    if not contacts:
        return "background", None
    if len(contacts) != 1:
        return "excluded", "window_intersects_multiple_contacts"
    event = contacts[0]
    if event["kind"] not in ("table_contact", "racket_hit"):
        return "excluded", "window_intersects_ambiguous_contact"
    lo, hi = event["pts_interval_seconds"]
    if start > lo + EPS or end < hi - EPS:
        return "excluded", "window_contains_partial_event"
    a, b = event["frame_interval"]
    positive = [i for i in window["member_rows"] if a <= index[i]["native_frame"] <= b]
    if not positive:
        return "excluded", "complete_event_has_no_member_candidate"
    return "positive", dict(window_index=window["window_index"], event_id=event["event_id"],
        video_id=window["video_id"], class_id=CLASSES[event["kind"]], positive_rows=positive)


def build(output):
    sys.path.insert(0, str(RUNTIME))
    from participant.event_window_v001.windows import build_windows
    protocol = read(EXP / "protocol.json")
    if (protocol["windows"]["radius_seconds"] != .08 or
            protocol["windows"]["confidence_minimum"] != .75 or
            protocol["windows"]["max_observed_gap_seconds"] != .08):
        raise ValueError("Frozen window configuration differs from runtime")
    parent_manifest = read(PARENT / "manifest.json")
    for name in ("features.npz", "index.jsonl", "folds.json"):
        if sha(PARENT / name) != parent_manifest["output_sha256"][name]:
            raise ValueError("Frozen parent dataset changed: " + name)
    allowed = set(read(POLICY)["video_ids"])
    index = lines(PARENT / "index.jsonl")
    videos = {c["clip_id"]: c for c in read(RESERVOIR / "runtime/videos.json")["clips"]}
    timeline = read(RESERVOIR / "training/timeline.json")
    if len(allowed) != 121 or set(videos) != allowed or {c["clip_id"] for c in timeline["clips"]} != allowed:
        raise ValueError("Only the authorized development121 may be prepared")
    if len(index) != 8466 or [r["row_index"] for r in index] != list(range(8466)):
        raise ValueError("Expected the unchanged8466 parent candidate identities")
    spec = importlib.util.spec_from_file_location("window_timeline_validation", SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    clips = scorer.validate_timeline(timeline)  # Validation only; never evaluate().
    by_video, observations = defaultdict(list), defaultdict(list)
    for row in index:
        if row["video_id"] not in allowed:
            raise ValueError("Candidate outside authorized development pool")
        by_video[row["video_id"]].append(row)
    for row in lines(RESERVOIR / "runtime/observations.jsonl"):
        if row["video_id"] not in allowed:
            raise ValueError("Observation outside authorized development pool")
        observations[row["video_id"]].append(row)
    if set(observations) != allowed:
        raise ValueError("Complete observation streams are required for121")
    windows = []
    for vid in sorted(allowed):
        video, clip = videos[vid], clips[vid]
        if any(video[k] != clip[k] for k in ("frame_count", "pts_seconds", "media_sha256")):
            raise ValueError("Parent timeline and observations refer to different media/time")
        candidates = by_video[vid]
        local = build_windows(video, observations[vid], candidates)
        for w in local:
            windows.append({**w, "window_index": len(windows),
                "center_row_index": candidates[w["center_row_index"]]["row_index"],
                "member_rows": [candidates[i]["row_index"] for i in w["member_rows"]]})
    if len(windows) != len(index) or {w["center_row_index"] for w in windows} != set(range(len(index))):
        raise ValueError("One label-free window is required per unchanged candidate")
    positive, background, excluded = [], [], []
    for window in windows:
        state, detail = classify_window(window, clips[window["video_id"]], index)
        if state == "positive":
            positive.append(detail)
        elif state == "background":
            background.append(window["window_index"])
        else:
            excluded.append(dict(window_index=window["window_index"], reason=detail))
    event_windows = defaultdict(list)
    for i, w in enumerate(positive):
        event_windows[w["event_id"]].append(i)
    events, unrepresented = [], []
    for vid in sorted(allowed):
        for event in clips[vid]["events"]:
            if event["kind"] not in ("table_contact", "racket_hit"):
                continue
            record = dict(event_id=event["event_id"], video_id=vid, class_id=CLASSES[event["kind"]])
            if event_windows[event["event_id"]]:
                events.append({**record, "positive_window_indices": event_windows[event["event_id"]]})
            else:
                unrepresented.append({**record, "frame_interval": event["frame_interval"],
                    "reason": "no_eligible_complete_window"})
    supervision = dict(classes=CLASSES, positive_windows=positive, events=events,
        background_windows=background, excluded_windows=excluded, unrepresented_events=unrepresented,
        semantics="Presence/class per full window; conditional location mass within whole event interval. Physical events average their positive windows. Partial/ambiguous/unknown windows never background.")
    parent_folds = read(PARENT / "folds.json")
    folds, held_seen = [], Counter()
    for fold in parent_folds["folds"]:
        train, held = set(fold["train_video_ids"]), set(fold["held_out_video_ids"])
        if train & held or train | held != allowed:
            raise ValueError("Frozen source membership differs")
        held_seen.update(held)
        folds.append({**fold,
            "train_event_indices": [i for i, e in enumerate(events) if e["video_id"] in train],
            "train_background_windows": [i for i in background if windows[i]["video_id"] in train],
            "held_out_window_indices": [w["window_index"] for w in windows if w["video_id"] in held]})
    if len(folds) != 10 or set(held_seen) != allowed or any(n != 1 for n in held_seen.values()):
        raise ValueError("Ten source-held-out folds must retain all121 videos exactly once")
    save(output / "windows.json", windows)
    save(output / "supervision.json", supervision)
    save(output / "folds.json", {**parent_folds, "folds": folds,
        "normalization": "Only member_rows union of legal positive/background training windows; no held-out rows."})
    counts = dict(videos=121, candidates=len(index), windows=len(windows),
        zero_candidate_video_ids=sorted(v for v in allowed if not by_video[v]), positive_windows=len(positive),
        positive_windows_by_class=dict(Counter(w["class_id"] for w in positive)),
        represented_events=len(events), represented_events_by_class=dict(Counter(e["class_id"] for e in events)),
        background_windows=len(background), excluded_windows=len(excluded),
        excluded_reasons=dict(Counter(w["reason"] for w in excluded)),
        unrepresented_events=len(unrepresented),
        unrepresented_by_class=dict(Counter(e["class_id"] for e in unrepresented)),
        window_member_count_distribution=dict(Counter(len(w["member_rows"]) for w in windows)),
        low_confidence_singleton_windows=sum(w["segment_id"]<0 for w in windows), folds=len(folds),
        training_runs=0, model_inference_calls=0, scoring_runs=0)
    inputs = [POLICY, PARENT/"manifest.json", PARENT/"features.npz", PARENT/"index.jsonl", PARENT/"folds.json",
        RESERVOIR/"runtime/videos.json", RESERVOIR/"runtime/observations.jsonl", RESERVOIR/"training/timeline.json"]
    sources = [Path(__file__), SCORER, RUNTIME/"participant/event_window_v001/windows.py",
        RUNTIME/"participant/event_decision_v001/candidates.py"]
    save(output / "manifest.json", dict(schema="native121_event_presence_location_windows.v1", counts=counts,
        features=dict(path=relative(PARENT/"features.npz"), sha256=sha(PARENT/"features.npz")),
        index=dict(path=relative(PARENT/"index.jsonl"), sha256=sha(PARENT/"index.jsonl")),
        protocol_sha256=sha(EXP/"protocol.json"), input_sha256={relative(p):sha(p) for p in inputs},
        source_sha256={relative(p):sha(p) for p in sources},
        output_sha256={n:sha(output/n) for n in ("windows.json", "supervision.json", "folds.json")},
        protected33_used=False, public15_used=False, original_features_rebuilt=False,
        scope="Development121 supervision only; source-declared coverage, no training or event scoring."))
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
        pid=os.getpid(), task="full_runtime_path/window-dataset", completed=False)
    try:
        counts = build(args.output)
        status.update(completed=True, exit_code=0, counts=counts)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(args.output/"run_status.json", status)
        (args.output/"exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
