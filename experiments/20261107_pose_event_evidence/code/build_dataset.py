"""Join frozen pose frames, exact same-frame summary44 and original safe labels.

No current TP/FP assessment or prediction score enters training rows/features.
No visual extraction, model fitting, normalization or event scoring is performed.
"""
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

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
POSE = ROOT / "experiments/20261103_pose_evidence_probe"
PROBE = POSE / "runs/server_pose_v001/extracted/runs/probe_v001"
DENSE = ROOT / "experiments/20261105_coverage_aware_events"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
HELPER = ROOT / "experiments/20261104_event_decision_rebuild/code/build_event_dataset.py"
VALIDATOR = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
CLASSES = {"table_contact": 0, "racket_hit": 1, "background": 2}
NAMES = {-1: "excluded", **{v: k for k, v in CLASSES.items()}}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def jsonl(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_jsonl(path, rows):
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def summarize(rows):
    result = {}
    for label, name in NAMES.items():
        selected = [r for r in rows if r["label"] == label]
        groups = Counter(r["group_id"] for r in selected)
        result[name] = dict(rows=len(selected), event_ids=len({r["event_id"] for r in selected if r["event_id"]}),
            weighting_groups=len(groups) if label >= 0 else 0,
            duplicate_rows_within_group=sum(v - 1 for v in groups.values()) if label >= 0 else 0,
            videos=len({r["video_id"] for r in selected}), sources=len({r["source_family"] for r in selected}))
    return result


def build(output, log):
    paths = dict(pose_manifest=POSE / "data/inputs_v001.json", pose_outputs=PROBE / "pose_outputs.jsonl",
        pose_status=PROBE / "run_status.json", pose_model_receipt=PROBE / "model_receipt.json",
        allowlist=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        videos=RESERVOIR / "runtime/videos.json", timeline=RESERVOIR / "training/timeline.json",
        source_groups=RESERVOIR / "metadata/video_groups.json", source_folds=RESERVOIR / "splits/lofo_by_video.json",
        dense_index=DENSE / "runs/dataset_v001/index.jsonl", dense_features=DENSE / "runs/dataset_v001/features.npz",
        dense_manifest=DENSE / "runs/dataset_v001/manifest.json",
        dense_outputs=DENSE / "runs/combined_runtime_v001/predictions.jsonl")
    input_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths.values()}
    sources = [Path(__file__), HELPER, VALIDATOR]
    source_hashes = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    save(output / "build_plan.json", dict(schema="pose_event_dataset.v1", input_sha256=input_hashes,
        source_sha256=source_hashes, classes=CLASSES, ordering="video_id then exact native_frame_id",
        background_group="video_id + floor(native PTS / 0.320), without rounding or nominal FPS",
        person_policy="All returned persons with original order, boxes, labels, scores, 17x3 keypoints and 17 raw keypoint scores",
        feature_policy="Only exact-frame cached summary44; no inference scores, TP/FP assessment, neighbor substitution or refitting",
        normalization="Not fitted here; each fold may use only eligible training-source rows",
        training_runs=0, model_forwards=0, scoring_runs=0, server_connections=0))

    allowed = set(read(paths["allowlist"])["video_ids"])
    videos = {v["clip_id"]: v for v in read(paths["videos"])["clips"]}
    groups = read(paths["source_groups"])
    timeline = read(paths["timeline"])
    if len(allowed) != 121 or set(videos) != allowed or set(groups) != allowed or {c["clip_id"] for c in timeline["clips"]} != allowed:
        raise ValueError("All runtime/timeline identities must equal development121")
    manifest, probe_status = read(paths["pose_manifest"]), read(paths["pose_status"])
    pose_rows = jsonl(paths["pose_outputs"])
    if (not probe_status["passed"] or probe_status["completed_model_calls"] != 921 or len(pose_rows) != 921
            or sha(paths["pose_outputs"]) != probe_status["output_sha256"]
            or sha(paths["pose_manifest"]) != probe_status["manifest_sha256"]):
        raise ValueError("Original pose probe identity or completion differs")
    candidates = {r["candidate_id"]: r for r in manifest["candidates"]}
    if len(candidates) != 921 or set(manifest["allowed_video_ids"]) != allowed:
        raise ValueError("Original pose candidates differ")
    # The old manifest also carries a denylist of IDs; no protected payload is opened.
    for video in manifest["videos"]:
        vid = video["video_id"]
        if vid not in allowed or video["camera_family"] != groups[vid]:
            raise ValueError("Pose media/source identity differs")
        if any(video[k] != videos[vid][k] for k in ("media_sha256", "width", "height", "frame_count", "pts_seconds")):
            raise ValueError("Pose and current native media differ")
    original_line = {}
    for line_index, row in enumerate(pose_rows):
        expected = candidates[row["candidate_id"]]
        if row["video_id"] not in allowed or row["candidate_id"] in original_line:
            raise ValueError("Invalid or duplicate pose identity")
        if any(row[k] != expected[k] for k in ("video_id", "native_frame_id", "pts_seconds", "rgb_sha256", "width", "height", "ball", "camera_family")):
            raise ValueError("Pose output and input identity differ")
        original_line[row["candidate_id"]] = line_index
    pose_rows.sort(key=lambda r: (r["video_id"], r["native_frame_id"]))

    dense_manifest = read(paths["dense_manifest"])
    for name, key in (("index.jsonl", "dense_index"), ("features.npz", "dense_features")):
        if sha(paths[key]) != dense_manifest["output_sha256"][name]:
            raise ValueError("Frozen dense dataset changed")
    dense_rows = jsonl(paths["dense_index"])
    dense_by_key = {(r["video_id"], r["native_frame"]): r for r in dense_rows}
    if len(dense_by_key) != len(dense_rows) or any(r["video_id"] not in allowed for r in dense_rows):
        raise ValueError("Invalid dense candidate identity")
    with np.load(paths["dense_features"], allow_pickle=False) as archive:
        cached_summary = archive["summary"]
        summary_names = archive["summary_names"]
    if cached_summary.shape != (len(dense_rows), 44) or summary_names.shape != (44,):
        raise ValueError("Unexpected frozen summary44 shape")

    index, persons, exact_summary, missing = [], [], [], []
    for row_index, row in enumerate(pose_rows):
        vid, frame = row["video_id"], row["native_frame_id"]
        dense_row = dense_by_key.get((vid, frame))
        summary_row = None
        if dense_row is None:
            missing.append(row["candidate_id"])
            exact_summary.append(np.full(44, np.nan, dtype=np.float64))
        else:
            if (dense_row["native_pts_seconds"] != row["pts_seconds"]
                    or any(dense_row["center_observation"][k] != row["ball"][k] for k in ("x", "y", "conf"))):
                raise ValueError("Same-frame dense cache has different PTS/ball")
            summary_row = dense_row["row_index"]
            exact_summary.append(cached_summary[summary_row].copy())
        raw, count = row["raw"], row["person_count"]
        if any(len(raw[k]) != count for k in ("boxes", "labels", "scores", "keypoints", "keypoints_scores")):
            raise ValueError("Pose raw person dimensions differ")
        all_people = []
        for person_index in range(count):
            keypoints, scores = raw["keypoints"][person_index], raw["keypoints_scores"][person_index]
            if len(keypoints) != 17 or any(len(point) != 3 for point in keypoints) or len(scores) != 17:
                raise ValueError("Expected raw COCO17 keypoints")
            all_people.append(dict(person_index=person_index, box_xyxy=raw["boxes"][person_index],
                label=raw["labels"][person_index], score=raw["scores"][person_index],
                keypoints=keypoints, keypoint_scores=scores))
        index.append(dict(row_index=row_index, candidate_id=row["candidate_id"], video_id=vid,
            native_frame_id=frame, pts_seconds=row["pts_seconds"], width=row["width"], height=row["height"],
            ball=row["ball"], source_family=groups[vid], person_count=count,
            pose_source_line_index=original_line[row["candidate_id"]], rgb_sha256=row["rgb_sha256"],
            summary44_available=summary_row is not None, summary_source_row_index=summary_row))
        persons.append(dict(row_index=row_index, candidate_id=row["candidate_id"], persons=all_people))

    helper = module("pose_original_safe_supervision", HELPER)
    validator = module("pose_original_timeline_validator", VALIDATOR)
    if helper.CLASSES != CLASSES:
        raise ValueError("Original class IDs changed")
    clips = validator.validate_timeline(timeline)
    bags, backgrounds, excluded, excluded_events, unrepresented = [], [], [], [], []
    for vid in sorted(allowed):
        local = [dict(row_index=r["row_index"], native_frame=r["native_frame_id"]) for r in index if r["video_id"] == vid]
        b, bg, ex, un, ee = helper.supervision_for_video(clips[vid], local)
        for bag in b:
            for i in bag["indices"]:
                index[i].update(label=bag["class_id"], label_name=bag["kind"], event_id=bag["event_id"],
                                group_id=f"{vid}:event:{bag['event_id']}")
        for i in bg:
            cell = int(np.floor(index[i]["pts_seconds"] / 0.320))
            index[i].update(label=2, label_name="background", event_id=None, group_id=f"{vid}:background_cell:{cell}")
        for row in ex:
            i = row["row_index"]
            index[i].update(label=-1, label_name="excluded", event_id=None, group_id=f"{vid}:excluded:{i}",
                            exclusion_reason=row["reason"], excluded_event_ids=row["event_ids"])
        bags += b; backgrounds += bg; excluded += ex; excluded_events += ee; unrepresented += un
    if Counter(r["label"] for r in index) != {0: 467, 1: 176, 2: 153, -1: 125} or len(excluded_events) != 120:
        raise ValueError("Existing pose supervision/exclusions changed")
    group_labels = defaultdict(set)
    for row in index:
        if row["label"] >= 0:
            group_labels[row["group_id"]].add(row["label"])
    if any(len(labels) != 1 for labels in group_labels.values()):
        raise ValueError("Weighting group crosses classes")
    summary = np.asarray(exact_summary, dtype=np.float64)
    available = np.asarray([r["summary44_available"] for r in index])
    if summary.shape != (921, 44) or not np.isfinite(summary[available]).all():
        raise ValueError("Invalid exact cached summary44")
    np.savez_compressed(output / "summary44.npz", summary=summary, summary_names=summary_names,
                        available=available,
                        source_row_indices=np.asarray([r["summary_source_row_index"] if r["summary44_available"] else -1 for r in index], dtype=np.int64))
    save_jsonl(output / "index.jsonl", index)
    save_jsonl(output / "persons.jsonl", persons)
    save(output / "supervision.json", dict(classes=CLASSES, bags=bags, background_indices=backgrounds,
        excluded_candidates=excluded, excluded_events=excluded_events, unrepresented_events=unrepresented,
        coverage_authority=timeline["coverage_authority"],
        semantics="Original complete-event safety rules applied to actual pose frames; existing labels only, no current TP/FP supervision"))

    pose_by_key = {(r["video_id"], r["native_frame_id"]): r["row_index"] for r in index}
    output_mapping, pose_mapping = [], defaultdict(list)
    for video in jsonl(paths["dense_outputs"]):
        vid = video["video_id"]
        if vid not in allowed:
            raise ValueError("Current output outside development121")
        for event in video["union"]:
            mapped_row = pose_by_key.get((vid, event["frame_id"]))
            number = len(output_mapping)
            output_mapping.append(dict(output_index=number, video_id=vid, candidate_id=event["candidate_id"],
                frame_id=event["frame_id"], pts_seconds=event["pts_seconds"], x=event["x"], y=event["y"],
                selected_model=event.get("selected_model"), available_models=event.get("available_models"),
                exact_pose_row_index=mapped_row, exact_frame_covered=mapped_row is not None))
            if mapped_row is not None:
                if index[mapped_row]["pts_seconds"] != event["pts_seconds"]:
                    raise ValueError("Exact output mapping native clock differs")
                pose_mapping[mapped_row].append(number)
    if len(output_mapping) != 763:
        raise ValueError("Expected current 763-event 2D output")
    save(output / "dense_output_mapping.json", dict(current_outputs=output_mapping,
        pose_to_dense_output_indices={str(i): pose_mapping[i] for i in range(len(index))},
        scope="Separate exact-frame inference routing only; not a training feature, target, selector or weight",
        current_TP_FP_read=False, current_prediction_scores_in_features=False, nearest_frame_substitution=False))

    folds, held_seen = [], Counter()
    for frozen in read(paths["source_folds"])["folds"]:
        train, held = set(frozen["train_video_ids"]), set(frozen["held_out_video_ids"])
        if train & held or train | held != allowed or held != {vid for vid in allowed if groups[vid] == frozen["held_out_family"]}:
            raise ValueError("Original source holdout changed")
        held_seen.update(held)
        folds.append(dict(frozen,
            train_rows=[r["row_index"] for r in index if r["video_id"] in train and r["label"] >= 0],
            held_out_rows=[r["row_index"] for r in index if r["video_id"] in held],
            held_out_eligible_rows=[r["row_index"] for r in index if r["video_id"] in held and r["label"] >= 0]))
    if len(folds) != 10 or set(held_seen) != allowed or set(held_seen.values()) != {1}:
        raise ValueError("Expected ten folds covering every video once")
    save(output / "folds.json", dict(folds=folds, video_groups=groups,
        held_out_prediction_policy="All921 pose rows, including125 excluded-supervision rows, receive their source-held-out prediction",
        weighting="Per fold: equal total weight per represented training source; within source equal weight per physical event/background320ms group; divide group weight across repeated rows. No class reweighting.",
        normalization="Fit only on train_rows within that fold; no held-out rows or source/global fitted statistics"))
    counts = dict(rows=len(index), people=sum(r["person_count"] for r in index), videos=len(allowed), source_families=len(set(groups.values())),
        eligible_rows=sum(r["label"] >= 0 for r in index), independent_weighting_groups=len(group_labels),
        by_class=summarize(index),
        by_source={group: summarize([r for r in index if r["source_family"] == group]) for group in sorted(set(groups.values()))},
        summary44_exact_rows=int(available.sum()), missing_summary44_candidate_ids=missing,
        current_2d_outputs=len(output_mapping), current_2d_exact_pose_coverage=sum(r["exact_frame_covered"] for r in output_mapping),
        excluded_event_count=len(excluded_events), excluded_row_reasons=dict(Counter(e["reason"] for e in excluded)),
        original_event_rows_max=max(map(lambda b: len(b["indices"]), bags)),
        training_runs=0, model_forwards=0, scoring_runs=0, server_connections=0)
    report = dict(schema="pose_event_dataset_inventory.v1", counts=counts, classes=CLASSES,
        summary_names=summary_names.tolist(), input_sha256=input_hashes, source_sha256=source_hashes,
        output_sha256={name: sha(output / name) for name in ("index.jsonl", "persons.jsonl", "summary44.npz", "supervision.json", "dense_output_mapping.json", "folds.json", "build_plan.json")},
        old_pose_model_sha256=probe_status["weights_sha256"], protected33_used=False, public15_used=False,
        current_TP_FP_used=False, current_prediction_scores_used=False,
        limitations=["Source-declared event labels are not player identity, wrist-keypoint or racket ground truth.",
                     "Each physical event ID/background320ms cell contributes one independent weighting unit; persons are correlated detections within a frame.",
                     "The original921 P1-centered frames do not cover all current2D outputs or all dense candidates.",
                     "No normalization, class weighting or person selection fitted here; training must respect original source folds.",
                     "Excluded-supervision frames remain available for honest held-out inference; no neighbor substitution."])
    if input_hashes != {p.relative_to(ROOT).as_posix(): sha(p) for p in paths.values()}:
        raise ValueError("Input changed during dataset build")
    save(output / "inventory.json", report)
    save(EXP / "analysis/dataset_inventory_v001.json", report)
    log(counts)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/dataset_v001")
    args = parser.parse_args()
    if args.output.resolve() != (EXP / "runs/dataset_v001").resolve():
        raise ValueError("This builder owns only runs/dataset_v001")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=[sys.executable, *sys.argv],
                 completed=False, exit_code=1, training_runs=0, model_forwards=0, scoring_runs=0, server_connections=0)
    def log(value):
        line = json.dumps(value, ensure_ascii=False)
        with (args.output / "console.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
    try:
        counts = build(args.output, log)
        state.update(completed=True, exit_code=0, rows=counts["rows"], eligible_rows=counts["eligible_rows"])
    except Exception:
        state["error"] = traceback.format_exc()
        (args.output / "stderr.log").write_text(state["error"], encoding="utf-8")
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start)
        save(args.output / "run_status.json", state)
        (args.output / "exit_code.txt").write_text(str(state["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
