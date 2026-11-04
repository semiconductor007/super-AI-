"""Join native121 observations and completed spatial evidence into event bags."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261104_event_decision_rebuild"
SOURCE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
POLICY = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
PARENT_OUTPUT = ROOT / "experiments/20261103_robust_table_and_heads/runs/head_evaluation_v001/parent/predictions.json"
PRIOR_DATASET = PREVIOUS / "runs/dataset_v002"
PRIOR_CODE = PREVIOUS / "code/build_event_dataset.py"
OLD_PACKAGE = PREVIOUS / "versions/v001/participant/pingpang/participant"
NEW_PACKAGE = EXP / "versions/v001/participant/pingpang/participant"
PLAN_SHA = "2b33ba3481ea5f1e296bb4d1d067a2a26b750384f85aec0ad6ea8ead0704b84d"
PUBLIC_WEIGHTS = {
    "table_sha256": "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df",
    "lifting_sha256": "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77",
}


def load_helper():
    spec = importlib.util.spec_from_file_location("previous_event_dataset", PRIOR_CODE)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


previous = load_helper()
read, save, sha = previous.read, previous.save, previous.sha


def completed_batch(evidence_root, allowed):
    """Read only an explicitly completed all121 collection, never partial success."""
    status = read(evidence_root / "batch_status.json")
    if (status.get("schema") != "spatial_evidence_batch.v1" or not status.get("completed") or
            status.get("exit_code") != 0 or not status.get("execute_requested") or
            int((evidence_root / "exit_code.txt").read_text()) != 0 or
            status.get("plan_sha256") != PLAN_SHA or status.get("training_runs") != 0 or
            status.get("scoring_runs") != 0 or not status.get("models_closed")):
        raise ValueError("Expected completed fixed all121 spatial evidence batch")
    receipts = {row["video_id"]: row for row in status["videos"]}
    if (len(status["videos"]) != len(receipts) or set(receipts) != allowed or
            any(row["status"] != "completed" for row in receipts.values()) or
            sum(row["candidates"] for row in receipts.values()) != 17028):
        raise ValueError("Spatial batch video/center coverage differs")
    loaded = read(evidence_root / "models_loaded.json")
    for model_receipt in (loaded, status["models_final"]):
        if any(model_receipt.get(key) != digest for key, digest in PUBLIC_WEIGHTS.items()):
            raise ValueError("Spatial evidence public model identity differs")
    return status, receipts


def video_evidence(evidence_root, video, observations, batch_receipt):
    vid = video["clip_id"]
    folder = evidence_root / "videos" / vid
    receipt = read(folder / "receipt.json")
    if receipt != batch_receipt or sha(folder / "evidence.json") != receipt["evidence_sha256"]:
        raise ValueError("Per-video evidence identity differs: " + vid)
    evidence = read(folder / "evidence.json")
    expected_meta = dict(video_id=vid, **{k: video[k] for k in
                         ("width", "height", "frame_count", "media_sha256")})
    if (evidence["video_id"] != vid or evidence["meta"] != expected_meta or
            evidence["reference_policy"] != "repair" or
            evidence["image_identity"]["rgb_sequence_sha256"] != receipt["rgb_sequence_sha256"] or
            evidence["image_identity"]["frame_count"] != video["frame_count"]):
        raise ValueError("Spatial media/native identity differs: " + vid)
    eligible = {f"{vid}:{o['native_frame']}": o for o in observations
                if not o["center_is_padding"] and o["detection"] is not None and o["detection"]["conf"] >= .75}
    windows = {w["candidate_id"]: w for w in evidence["windows"]}
    if len(windows) != len(evidence["windows"]) or set(windows) != set(eligible):
        raise ValueError("Dense spatial centers differ from native observations: " + vid)
    for cid, window in windows.items():
        observed = eligible[cid]
        if (window["status"] not in ("inferred", "unavailable") or
                window["center_frame_id"] != observed["native_frame"] or
                window["center_pts_seconds"] != observed["native_pts_seconds"] or
                window["center_xy"] != [observed["detection"][k] for k in ("x", "y")]):
            raise ValueError("Spatial window is not its exact native observation")
    return evidence, {str(p.relative_to(evidence_root)): sha(p) for p in
                     (folder / "evidence.json", folder / "receipt.json")}


def parent_membership(rows, original):
    """Validate the actual799 emitted stream, independently of source labels."""
    original_index = {(vid, c["native_frame"]): c for vid, items in original.items() for c in items}
    keys = set()
    for row in rows:
        key = row["clip_id"], row["native_frame_id"]
        if key in keys or key not in original_index:
            raise ValueError("Emitted P1 is not a unique pre-cooldown native candidate")
        anchor = original_index[key]
        if (row["pts_seconds"] != anchor["native_pts_seconds"] or
                any(row[k] != anchor["center_observation"][k] for k in ("x", "y"))):
            raise ValueError("Emitted P1 changed native time or XY")
        keys.add(key)
    if len(keys) != 799:
        raise ValueError("Fixed emitted P1 identity count differs")
    return keys


def build(evidence_root, output):
    import numpy as np
    # Import each inner package by its own name, avoiding competing participant namespaces.
    for path in (OLD_PACKAGE, NEW_PACKAGE):
        sys.path.insert(0, str(path))
    from event_decision_v001.candidates import build_pool
    from event_decision_v001.native_features import extract_candidate, SLOT_CHANNELS, SUMMARY_NAMES
    from event_decision_v001.trajectory_features import augment, EXTRA_NAMES
    from spatial_event_context_v001 import SpatialEvidence, nominate_3d, source_features
    from spatial_event_context_v001.features import FEATURE_NAMES, SOURCE_NAMES

    paths = {name: SOURCE / name for name in ("runtime/videos.json", "runtime/observations.jsonl",
             "runtime/candidates.jsonl", "training/timeline.json", "metadata/video_groups.json", "splits/lofo_by_video.json")}
    allowed = set(read(POLICY)["video_ids"])
    videos = {v["clip_id"]: v for v in read(paths["runtime/videos.json"])["clips"]}
    groups = read(paths["metadata/video_groups.json"])
    timeline = read(paths["training/timeline.json"])
    if len(allowed) != 121 or set(videos) != allowed or set(groups) != allowed or {c["clip_id"] for c in timeline["clips"]} != allowed:
        raise ValueError("Video index, source groups and timeline must equal authorized development121")
    batch, receipts = completed_batch(evidence_root, allowed)
    spec = importlib.util.spec_from_file_location("spatial_dataset_timeline", previous.SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    clips = scorer.validate_timeline(timeline)
    observations = previous.grouped_rows(paths["runtime/observations.jsonl"], allowed)
    original = previous.grouped_rows(paths["runtime/candidates.jsonl"], allowed)
    if set(observations) != allowed or sum(map(len, original.values())) != 921:
        raise ValueError("Original observation/candidate pool differs")
    parent_keys = parent_membership(read(PARENT_OUTPUT), original)
    prior_manifest = read(PRIOR_DATASET / "manifest.json")
    if sha(PRIOR_DATASET / "index.jsonl") != prior_manifest["output_sha256"]["index.jsonl"]:
        raise ValueError("Prior fixed8466 candidate index changed")
    prior_rows = previous.grouped_rows(PRIOR_DATASET / "index.jsonl", allowed)
    prior = {r["candidate_id"]: r for rows in prior_rows.values() for r in rows}
    if len(prior) != 8466:
        raise ValueError("Prior full2D candidate identity differs")

    sequence, summary27, context, context_masks, index = [], [], [], [], []
    pool_diagnostics, nomination_diagnostics, feature_coverage = {}, {}, {}
    bags, backgrounds, excluded, unrepresented, excluded_events = [], [], [], [], []
    evidence_hashes = {name: sha(evidence_root / name) for name in
                       ("batch_status.json", "exit_code.txt", "models_loaded.json")}
    context_names = tuple(FEATURE_NAMES) + tuple(SOURCE_NAMES)
    for vid in sorted(allowed):
        video, clip = videos[vid], clips[vid]
        if any(video[k] != clip[k] for k in ("frame_count", "pts_seconds", "media_sha256")):
            raise ValueError("Timeline media/native clock differs from observation index")
        evidence, hashes = video_evidence(evidence_root, video, observations[vid], receipts[vid])
        evidence_hashes.update(hashes)
        spatial = SpatialEvidence(evidence)
        external, nomination_diagnostics[vid] = nominate_3d(video, observations[vid], spatial)
        pool, pool_diagnostics[vid] = build_pool(video, observations[vid], original[vid], external)
        feature_observations = [{"frame_id": o["native_frame"], "pts": o["native_pts_seconds"], **o["detection"]}
                                for o in observations[vid] if not o["center_is_padding"] and o["detection"] is not None]
        current_index, coverage = [], Counter()
        for candidate in pool:
            f = candidate["native_frame"]
            cid = candidate["candidate_id"]
            old = prior.get(cid)
            if old is not None and any(candidate[k] != old[k] for k in
                                       ("video_id", "native_frame", "native_pts_seconds", "center_observation", "width", "height")):
                raise ValueError("Spatial union changed an original2D native center")
            feature = extract_candidate(feature_observations, f, video["pts_seconds"], video["width"], video["height"])
            if feature["status_2d"] != "available" or feature["slots"][7]["native_frame"] != f:
                raise ValueError("Candidate has no exact observed feature center")
            geometry = spatial.extract(candidate)
            emitted = (vid, f) in parent_keys
            source = source_features(candidate, p1_emitted=emitted)
            if tuple(geometry["names"] + source["names"]) != context_names:
                raise ValueError("Context feature order differs")
            row = {**candidate, "row_index": len(index), "camera_family": groups[vid],
                   "in_previous_2d_pool": old is not None, "added_by_spatial": old is None, "p1_emitted": emitted}
            index.append(row); current_index.append(row)
            sequence.append(feature["sequence_2d"]); summary27.append(feature["summary_2d"])
            context.append(geometry["values"] + source["values"])
            context_masks.append(geometry["masks"] + source["masks"])
            coverage.update({name: int(mask) for name, mask in zip(context_names, context_masks[-1])})
        feature_coverage[vid] = dict(coverage)
        b, bg, ex, un, ee = previous.supervision_for_video(clip, current_index)
        bags.extend(b); backgrounds.extend(bg); excluded.extend(ex)
        unrepresented.extend(un); excluded_events.extend(ee)

    new_ids = {r["candidate_id"] for r in index}
    candidate_video_ids = {r["video_id"] for r in index}
    if len(new_ids) != len(index) or not set(prior) <= new_ids or set(pool_diagnostics) != allowed:
        raise ValueError("Expanded union must preserve all8466 old candidates and process all121 videos")
    for bag_index, bag in enumerate(bags):
        bag["bag_index"] = bag_index
    sequence = np.asarray(sequence, dtype=np.float64)
    summary27 = np.asarray(summary27, dtype=np.float64)
    summary = augment(sequence, summary27)
    context, context_masks = np.asarray(context, dtype=np.float64), np.asarray(context_masks, dtype=np.float64)
    if (sequence.shape != (len(index), 15, 23) or summary.shape != (len(index), 44) or
            context.shape != (len(index), 28) or context_masks.shape != context.shape or
            not all(np.isfinite(a).all() for a in (sequence, summary, context, context_masks)) or
            not np.isin(context_masks, [0, 1]).all() or np.any(context[context_masks == 0] != 0)):
        raise ValueError("Unexpected final spatial feature shape, masks or numerics")
    np.savez_compressed(output / "features.npz", sequence=sequence, summary=summary, summary27=summary27,
                        context=context, context_masks=context_masks, context_names=np.asarray(context_names),
                        slot_channel_names=np.asarray(SLOT_CHANNELS), summary_names=np.asarray(tuple(SUMMARY_NAMES) + tuple(EXTRA_NAMES)))
    (output / "index.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n" for r in index), encoding="utf-8")
    save(output / "supervision.json", {"classes": previous.CLASSES, "bags": bags, "background_indices": backgrounds,
         "excluded_indices": [r["row_index"] for r in excluded], "excluded_candidates": excluded,
         "unrepresented_events": unrepresented, "excluded_events": excluded_events,
         "semantics": "One latent event per complete bag; source-declared evaluable non-contact background; labels are never features."})
    folds, held_out_seen = [], Counter()
    for frozen in read(paths["splits/lofo_by_video.json"])["folds"]:
        train, held = set(frozen["train_video_ids"]), set(frozen["held_out_video_ids"])
        family = frozen["held_out_family"]
        if train & held or train | held != allowed or held != {v for v in allowed if groups[v] == family}:
            raise ValueError("Frozen source fold separation differs")
        held_out_seen.update(held)
        folds.append({**frozen, "train_rows": [r["row_index"] for r in index if r["video_id"] in train],
                      "held_out_rows": [r["row_index"] for r in index if r["video_id"] in held],
                      "train_bag_indices": [i for i, b in enumerate(bags) if b["video_id"] in train],
                      "train_background_indices": [i for i in backgrounds if index[i]["video_id"] in train]})
    if len(folds) != 10 or set(held_out_seen) != allowed or any(n != 1 for n in held_out_seen.values()):
        raise ValueError("Expected10 folds and one held-out membership per video")
    save(output / "folds.json", {"folds": folds, "video_groups": groups,
         "normalization": "Fit only legal train-bag/background rows per fold, including each feature's availability mask."})
    counts = dict(videos=len(videos), zero_candidate_video_ids=sorted(allowed - candidate_video_ids),
        source_families=len(set(groups.values())), candidates=len(index), original_candidates=921,
        previous_2d_candidates=8466, previous_2d_candidates_preserved=True,
        added_by_spatial=sum(r["added_by_spatial"] for r in index),
        independent_3d_nominations=sum(d["proposals"] for d in nomination_diagnostics.values()),
        bags=len(bags), bag_kinds=dict(Counter(b["kind"] for b in bags)),
        bag_member_rows=sum(len(b["indices"]) for b in bags), background_rows=len(backgrounds), excluded_rows=len(excluded),
        unrepresented_events=len(unrepresented), unrepresented_kinds=dict(Counter(r["kind"] for r in unrepresented)),
        excluded_events=len(excluded_events), folds=len(folds), training_runs=0, model_inference_calls=0)
    code = [Path(__file__), PRIOR_CODE, previous.SCORER, EXP / "protocol.json"]
    code += [OLD_PACKAGE / "event_decision_v001" / n for n in
             ("candidates.py", "e03_events.py", "native_features.py", "trajectory_features.py", "normalization.py")]
    code += [NEW_PACKAGE / "spatial_event_context_v001" / n for n in ("__init__.py", "features.py", "candidates.py")]
    source_paths = [POLICY, PARENT_OUTPUT, PRIOR_DATASET / "manifest.json", PRIOR_DATASET / "index.jsonl", *paths.values()]
    save(output / "manifest.json", dict(schema="native121_spatial_whole_event_bags.v1", counts=counts,
        input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths},
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in code},
        output_sha256={n: sha(output / n) for n in ("features.npz", "index.jsonl", "supervision.json", "folds.json")},
        evidence_root=str(evidence_root), evidence_sha256=evidence_hashes,
        evidence_batch_plan_sha256=batch["plan_sha256"], candidate_pool_diagnostics=pool_diagnostics,
        nomination_diagnostics=nomination_diagnostics, context_feature_coverage=feature_coverage,
        protected33_used=False, scope="Development121 interval bags; source-declared coverage, no independent validation or new labels."))
    return counts


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--evidence-root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, completed=False)
    try:
        counts = build(args.evidence_root.resolve(), args.output)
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
