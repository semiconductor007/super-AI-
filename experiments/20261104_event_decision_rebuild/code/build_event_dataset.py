"""Build native121 candidate features and whole-event bags, without model fitting."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / "experiments/20261104_event_decision_rebuild"
RUNTIME = EXP / "versions/v001/participant/pingpang"
SOURCE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
POLICY = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
CLASSES = {"table_contact": 0, "racket_hit": 1, "background": 2}
CONTACT_KINDS = {"table_contact", "racket_hit", "other_contact", "unknown_contact"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped_rows(path, allowed):
    rows = defaultdict(list)
    with path.open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if row["video_id"] not in allowed:
                    raise ValueError("Input row outside authorized development121")
                rows[row["video_id"]].append(row)
    return rows


def supervision_for_video(clip, index):
    """Assign entire unambiguous event bags; never label every bag member positive."""
    video_id = clip["clip_id"]
    contacts = [e for e in clip["events"] if e["kind"] in CONTACT_KINDS]
    bags, unrepresented, excluded_events = [], [], []
    positive_rows = set()
    for event in contacts:
        if event["kind"] not in ("table_contact", "racket_hit"):
            continue
        a, b = event["frame_interval"]
        lo, hi = event["pts_interval_seconds"]
        record = {"event_id": event["event_id"], "video_id": video_id,
                  "kind": event["kind"], "class_id": CLASSES[event["kind"]],
                  "frame_interval": [a, b], "pts_interval_seconds": [lo, hi]}
        reason = None
        if any(clip["states"][f] != "evaluable" for f in range(a, b + 1)):
            reason = "event_interval_intersects_unknown"
        elif any(max(a, other["frame_interval"][0]) <= min(b, other["frame_interval"][1])
                 for other in contacts if other["event_id"] != event["event_id"]):
            reason = "event_interval_overlaps_other_contact"
        elif any(lo < gap.get("pts_interval_seconds", gap.get("time_interval_seconds"))[1]
                 and hi > gap.get("pts_interval_seconds", gap.get("time_interval_seconds"))[0]
                 for gap in clip.get("unknown_time_gaps", [])):
            reason = "event_interval_crosses_unknown_time_gap"
        if reason:
            excluded_events.append({**record, "reason": reason})
            continue
        indices = [r["row_index"] for r in index if a <= r["native_frame"] <= b]
        if not indices:
            unrepresented.append({**record, "reason": "no_observed_candidate_in_complete_interval"})
            continue
        if positive_rows.intersection(indices):
            raise ValueError("A candidate cannot supervise two distinct event bags")
        positive_rows.update(indices)
        bags.append({**record, "indices": indices})

    background, excluded = [], []
    for row in index:
        i, frame = row["row_index"], row["native_frame"]
        if i in positive_rows:
            continue
        covered = [e["event_id"] for e in contacts if e["frame_interval"][0] <= frame <= e["frame_interval"][1]]
        if clip["states"][frame] != "evaluable":
            excluded.append({"row_index": i, "reason": "unknown_frame", "event_ids": covered})
        elif covered:
            excluded.append({"row_index": i, "reason": "contact_without_eligible_complete_bag", "event_ids": covered})
        else:
            background.append(i)
    assert positive_rows | set(background) | {r["row_index"] for r in excluded} == {r["row_index"] for r in index}
    return bags, background, excluded, unrepresented, excluded_events


def build(output):
    import numpy as np
    sys.path.insert(0, str(RUNTIME))
    from participant.event_decision_v001.candidates import build_pool
    from participant.event_decision_v001.native_features import extract_candidate, SLOT_CHANNELS, SUMMARY_NAMES
    from participant.event_decision_v001.trajectory_features import augment, EXTRA_NAMES

    paths = {name: SOURCE / name for name in ("runtime/videos.json", "runtime/observations.jsonl",
             "runtime/candidates.jsonl", "training/timeline.json", "metadata/video_groups.json", "splits/lofo_by_video.json")}
    allowed = set(read(POLICY)["video_ids"])
    videos = {v["clip_id"]: v for v in read(paths["runtime/videos.json"])["clips"]}
    groups = read(paths["metadata/video_groups.json"])
    timeline = read(paths["training/timeline.json"])
    if len(allowed) != 121 or set(videos) != allowed or set(groups) != allowed or {c["clip_id"] for c in timeline["clips"]} != allowed:
        raise ValueError("Video index, source groups and timeline must equal authorized development121")
    spec = importlib.util.spec_from_file_location("event_dataset_timeline", SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    clips = scorer.validate_timeline(timeline)
    observations = grouped_rows(paths["runtime/observations.jsonl"], allowed)
    original = grouped_rows(paths["runtime/candidates.jsonl"], allowed)
    if set(observations) != allowed or sum(map(len, original.values())) != 921:
        raise ValueError("Original observation/candidate pool differs")

    sequence, summary27, index, pool_diagnostics = [], [], [], {}
    bags, backgrounds, excluded, unrepresented, excluded_events = [], [], [], [], []
    for vid in sorted(allowed):
        video, clip = videos[vid], clips[vid]
        if any(video[k] != clip[k] for k in ("frame_count", "pts_seconds", "media_sha256")):
            raise ValueError("Timeline media/native clock differs from observation index")
        pool, pool_diagnostics[vid] = build_pool(video, observations[vid], original[vid])
        feature_observations = [{"frame_id": o["native_frame"], "pts": o["native_pts_seconds"], **o["detection"]}
                                for o in observations[vid] if not o["center_is_padding"] and o["detection"] is not None]
        current_index = []
        for candidate in pool:
            f = candidate["native_frame"]
            if candidate["video_id"] != vid or candidate["candidate_id"] != f"{vid}:{f}" or candidate["native_pts_seconds"] != video["pts_seconds"][f]:
                raise ValueError("Candidate source/native identity differs")
            feature = extract_candidate(feature_observations, f, video["pts_seconds"], video["width"], video["height"])
            if feature["status_2d"] != "available" or feature["slots"][7]["native_frame"] != f:
                raise ValueError("Candidate has no exact observed feature center")
            row = {**candidate, "row_index": len(index), "camera_family": groups[vid]}
            index.append(row)
            current_index.append(row)
            sequence.append(feature["sequence_2d"])
            summary27.append(feature["summary_2d"])
        b, bg, ex, un, ee = supervision_for_video(clip, current_index)
        bags.extend(b); backgrounds.extend(bg); excluded.extend(ex)
        unrepresented.extend(un); excluded_events.extend(ee)

    candidate_video_ids = {r["video_id"] for r in index}
    if len({r["candidate_id"] for r in index}) != len(index) or not candidate_video_ids <= allowed:
        raise ValueError("Candidate IDs must be unique and belong to authorized videos")
    if set(pool_diagnostics) != set(videos) or set(pool_diagnostics) != allowed:
        raise ValueError("Candidate construction must process all121 videos, including empty pools")
    for bag_index, bag in enumerate(bags):
        bag["bag_index"] = bag_index
    sequence = np.asarray(sequence, dtype=np.float64)
    summary27 = np.asarray(summary27, dtype=np.float64)
    summary = augment(sequence, summary27)
    if sequence.shape != (len(index), 15, 23) or summary.shape != (len(index), 44) or not np.isfinite(summary).all():
        raise ValueError("Unexpected final feature shape/numerics")
    np.savez_compressed(output / "features.npz", sequence=sequence, summary=summary, summary27=summary27,
                        slot_channel_names=np.asarray(SLOT_CHANNELS), summary_names=np.asarray(tuple(SUMMARY_NAMES) + tuple(EXTRA_NAMES)))
    (output / "index.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in index), encoding="utf-8")
    save(output / "supervision.json", {"classes": CLASSES, "bags": bags, "background_indices": backgrounds,
         "excluded_indices": [r["row_index"] for r in excluded], "excluded_candidates": excluded,
         "unrepresented_events": unrepresented, "excluded_events": excluded_events,
         "semantics": "One latent event per complete bag; no per-frame positive labels or midpoint targets. Background is provisional source-declared evaluable non-contact."})

    folds, held_out_seen = [], Counter()
    frozen_folds = read(paths["splits/lofo_by_video.json"])["folds"]
    for frozen in frozen_folds:
        train, held = set(frozen["train_video_ids"]), set(frozen["held_out_video_ids"])
        family = frozen["held_out_family"]
        if train & held or train | held != allowed or held != {v for v in allowed if groups[v] == family}:
            raise ValueError("Frozen video fold source separation differs")
        held_out_seen.update(held)
        folds.append({**frozen, "train_rows": [r["row_index"] for r in index if r["video_id"] in train],
                      "held_out_rows": [r["row_index"] for r in index if r["video_id"] in held],
                      "train_bag_indices": [i for i, b in enumerate(bags) if b["video_id"] in train],
                      "train_background_indices": [i for i in backgrounds if index[i]["video_id"] in train]})
    if len(folds) != 10 or set(held_out_seen) != allowed or any(n != 1 for n in held_out_seen.values()):
        raise ValueError("Expected ten folds and exactly one held-out membership per video")
    save(output / "folds.json", {"folds": folds, "video_groups": groups,
         "normalization": "Fit only on each fold's eligible train-bag/background rows, never all train_rows or held-out rows."})
    counts = {"videos": len(videos), "zero_candidate_video_ids": sorted(allowed - candidate_video_ids),
              "source_families": len(set(groups.values())), "candidates": len(index),
              "original_candidates": 921, "bags": len(bags), "bag_kinds": dict(Counter(b["kind"] for b in bags)),
              "bag_member_rows": sum(len(b["indices"]) for b in bags), "background_rows": len(backgrounds),
              "excluded_rows": len(excluded), "excluded_reasons": dict(Counter(r["reason"] for r in excluded)),
              "unrepresented_events": len(unrepresented), "unrepresented_kinds": dict(Counter(r["kind"] for r in unrepresented)),
              "excluded_events": len(excluded_events), "folds": len(folds), "training_runs": 0, "model_inference_calls": 0}
    source_code = [Path(__file__), SCORER] + [RUNTIME / "participant/event_decision_v001" / n for n in
                  ("candidates.py", "e03_events.py", "native_features.py", "trajectory_features.py", "normalization.py")]
    save(output / "manifest.json", {"schema": "native121_whole_event_bags.v1", "counts": counts,
         "input_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in [POLICY, *paths.values()]},
         "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in source_code},
         "output_sha256": {n: sha(output / n) for n in ("features.npz", "index.jsonl", "supervision.json", "folds.json")},
         "candidate_pool_diagnostics": pool_diagnostics, "protected33_used": False,
         "scope": "Development121 interval-bag preparation; source-declared annotation coverage, no independent validation or new labels."})
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = {"started_utc": datetime.now(timezone.utc).isoformat(), "command": sys.argv, "completed": False}
    try:
        counts = build(args.output)
        status.update(completed=True, exit_code=0, counts=counts)
        print(json.dumps(counts, ensure_ascii=False), flush=True)
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - started)
        save(args.output / "run_status.json", status)


if __name__ == "__main__":
    main()
