"""Build one dense native121 dataset with frozen parent label safety rules."""
import argparse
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
RUNTIME = EXP / "versions/v001/participant/pingpang"
SOURCE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
PARENT = ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002"
PARENT_HELPER = ROOT / "experiments/20261104_event_decision_rebuild/code/build_event_dataset.py"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(output, log):
    import numpy as np
    protocol_path = EXP / "protocol_v001.json"
    protocol = read(protocol_path)
    assert protocol["schema"] == "dense_native_center_event_context.v1"
    assert protocol["candidate_pool"]["development_inventory"] == dict(parent=8466, dense=17028, maximum_candidates_per_video=768)
    assert protocol["training"]["fits"] == 10 and protocol["training"]["epochs"] == 80
    assert not any(protocol["operations"][k] for k in ("public15_used", "protected33_used", "ssh", "official_default_changed"))
    parent = load_module("frozen_parent_dense_supervision", PARENT_HELPER)
    sys.path.insert(0, str(RUNTIME))
    from participant.dense_context_v001.runtime import build_inputs
    from participant.event_decision_v001.native_features import SLOT_CHANNELS, SUMMARY_NAMES
    from participant.event_decision_v001.trajectory_features import EXTRA_NAMES

    paths = {name: SOURCE / name for name in ("runtime/videos.json", "runtime/observations.jsonl", "runtime/candidates.jsonl",
        "training/timeline.json", "metadata/video_groups.json", "splits/lofo_by_video.json")}
    paths.update(policy=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        parent_index=PARENT / "index.jsonl", parent_folds=PARENT / "folds.json",
        coverage=EXP / "analysis/coverage_diagnosis_v001.json", protocol=protocol_path)
    sources = [Path(__file__).resolve(), PARENT_HELPER, parent.SCORER]
    for package in ("dense_context_v001", "event_decision_v001", "event_window_v001"):
        sources.extend(sorted((RUNTIME / "participant" / package).glob("*.py")))
    source_sha = {path.relative_to(ROOT).as_posix(): sha(path) for path in sources}
    input_sha = {path.relative_to(ROOT).as_posix(): sha(path) for path in paths.values()}
    save(output / "build_plan.json", dict(protocol_sha256=sha(protocol_path), input_sha256=input_sha,
        source_sha256=source_sha, feature_method="Full runtime build_inputs once per video; no old feature/context cache reuse",
        command=sys.argv, pid=os.getpid(), training_runs=0, model_inference_calls=0, scoring_runs=0))
    allowed = set(read(paths["policy"])["video_ids"])
    videos = {v["clip_id"]: v for v in read(paths["runtime/videos.json"])["clips"]}
    groups = read(paths["metadata/video_groups.json"])
    timeline = read(paths["training/timeline.json"])
    assert len(allowed) == 121 and set(videos) == set(groups) == {c["clip_id"] for c in timeline["clips"]} == allowed
    validator = load_module("frozen_dense_timeline_validation", parent.SCORER)
    clips = validator.validate_timeline(timeline)  # Structural validation only; no evaluate or matching call.
    observations = parent.grouped_rows(paths["runtime/observations.jsonl"], allowed)
    original = parent.grouped_rows(paths["runtime/candidates.jsonl"], allowed)
    assert set(observations) == allowed and sum(map(len, original.values())) == 921
    parent_rows = [json.loads(line) for line in paths["parent_index"].read_text(encoding="utf-8").splitlines()]
    parent_by_id = {row["candidate_id"]: row for row in parent_rows}
    assert len(parent_by_id) == 8466

    index, all_windows, sequences, summaries, diagnostics = [], [], [], [], {}
    bags, backgrounds, excluded, unrepresented, excluded_events = [], [], [], [], []
    old_preserved = 0
    for number, vid in enumerate(sorted(allowed), 1):
        video, clip = videos[vid], clips[vid]
        assert all(video[k] == clip[k] for k in ("frame_count", "pts_seconds", "media_sha256"))
        pool, sequence, summary, windows, diagnostic = build_inputs(video, observations[vid], original[vid])
        n, offset = len(pool), len(index)
        assert np.asarray(sequence).shape == (n, 15, 23) and np.asarray(summary).shape == (n, 44)
        assert np.isfinite(sequence).all() and np.isfinite(summary).all()
        assert len(windows) == n and [w["center_row_index"] for w in windows] == list(range(n))
        local_index = []
        for local_row, candidate in enumerate(pool):
            frame = candidate["native_frame"]
            assert candidate["video_id"] == vid and candidate["candidate_id"] == f"{vid}:{frame}"
            assert candidate["native_pts_seconds"] == video["pts_seconds"][frame]
            previous = parent_by_id.get(candidate["candidate_id"])
            if previous is not None:
                assert candidate == {k:v for k,v in previous.items() if k not in ("row_index", "camera_family")}
                old_preserved += 1
            row = dict(candidate, row_index=offset + local_row, camera_family=groups[vid])
            index.append(row)
            local_index.append(row)
        for local_id, window in enumerate(windows):
            members = window["member_rows"]
            assert all(0 <= member < n for member in members)
            assert window["center_row_index"] in members
            all_windows.append(dict(window, window_index=offset + local_id, video_id=vid,
                window_id=f"{vid}:w{window['center_frame']}", center_row_index=offset + window["center_row_index"],
                member_rows=[offset + member for member in members]))
        sequences.append(np.asarray(sequence, dtype=np.float64))
        summaries.append(np.asarray(summary, dtype=np.float64))
        diagnostics[vid] = diagnostic
        b, bg, ex, un, ee = parent.supervision_for_video(clip, local_index)
        bags.extend(b); backgrounds.extend(bg); excluded.extend(ex); unrepresented.extend(un); excluded_events.extend(ee)
        if number % 20 == 0 or number == len(allowed):
            log(dict(videos_completed=number, candidates_so_far=len(index)))
    assert old_preserved == 8466 and len(index) == 17028
    assert len({r["candidate_id"] for r in index}) == 17028
    assert len(all_windows) == len(index)
    assert [w["window_index"] for w in all_windows] == [w["center_row_index"] for w in all_windows] == list(range(len(index)))
    for i, bag in enumerate(bags):
        bag["bag_index"] = i
    sequence, summary = np.concatenate(sequences), np.concatenate(summaries)
    np.savez_compressed(output / "features.npz", sequence=sequence, summary=summary,
        slot_channel_names=np.asarray(SLOT_CHANNELS), summary_names=np.asarray(tuple(SUMMARY_NAMES) + tuple(EXTRA_NAMES)))
    (output / "index.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in index), encoding="utf-8")
    save(output / "windows.json", all_windows)
    save(output / "supervision.json", dict(classes=parent.CLASSES, bags=bags, background_indices=backgrounds,
        excluded_indices=[r["row_index"] for r in excluded], excluded_candidates=excluded,
        unrepresented_events=unrepresented, excluded_events=excluded_events,
        semantics="Unchanged parent label safety; event interval bag, not all-member-positive or midpoint. Background refers to candidate center, not surrounding context."))

    folds, seen = [], Counter()
    parent_folds = read(paths["parent_folds"])["folds"]
    frozen_folds = read(paths["splits/lofo_by_video.json"])["folds"]
    for frozen, previous in zip(frozen_folds, parent_folds):
        train, held = set(frozen["train_video_ids"]), set(frozen["held_out_video_ids"])
        assert train | held == allowed and not train & held
        assert held == {vid for vid in allowed if groups[vid] == frozen["held_out_family"]}
        assert all(frozen[k] == previous[k] for k in ("fold_id", "held_out_family", "train_video_ids", "held_out_video_ids"))
        seen.update(held)
        train_rows = [r["row_index"] for r in index if r["video_id"] in train]
        held_rows = [r["row_index"] for r in index if r["video_id"] in held]
        train_bags = [i for i,b in enumerate(bags) if b["video_id"] in train]
        train_background = [i for i in backgrounds if index[i]["video_id"] in train]
        norm = sorted(set(train_background) | {i for b in train_bags for i in bags[b]["indices"]})
        assert not set(norm) & set(held_rows) and not set(norm) & {r["row_index"] for r in excluded}
        folds.append(dict(frozen, train_rows=train_rows, held_out_rows=held_rows,
            train_bag_indices=train_bags, held_out_bag_indices=[i for i,b in enumerate(bags) if b["video_id"] in held],
            train_background_indices=train_background, normalization_rows=norm,
            train_window_indices=train_rows, held_out_window_indices=held_rows))
    assert len(folds) == 10 and set(seen) == allowed and all(n == 1 for n in seen.values())
    save(output / "folds.json", dict(folds=folds, video_groups=groups,
        normalization="Only training-side legal bag members/background; context members are not fitted unless independently legal training centers."))
    coverage = read(paths["coverage"])
    index_by_video = defaultdict(list)
    for row in index:
        index_by_video[row["video_id"]].append(row)
    new_bag_ids = {b["event_id"] for b in bags}
    original28 = []
    for event in coverage["event_details"]:
        if "no_candidate28" not in event["target_groups"]:
            continue
        a,b = event["frame_interval"]
        members = [r["row_index"] for r in index_by_video[event["video_id"]] if a <= r["native_frame"] <= b]
        original28.append(dict(event_id=event["event_id"], video_id=event["video_id"]
            ,frame_interval=[a,b], candidate_rows=members, candidate_frames=[index[i]["native_frame"] for i in members],
            local_bag_present=event["event_id"] in new_bag_ids))
    assert len(original28) == 28 and sum(bool(e["candidate_rows"]) for e in original28) == 18
    counts = dict(videos=121, source_families=10, candidates=len(index), windows=len(all_windows),
        original_p1_candidates=921, preserved_parent_candidates=old_preserved, new_candidates=len(index)-old_preserved,
        maximum_candidates_per_video=max(map(len,index_by_video.values())),
        bags=len(bags), bag_kinds=dict(Counter(b["kind"] for b in bags)),
        bag_member_rows=sum(len(b["indices"]) for b in bags), background_rows=len(backgrounds), excluded_rows=len(excluded),
        normalization_legal_rows=sum(len(b["indices"]) for b in bags)+len(backgrounds),
        excluded_reasons=dict(Counter(e["reason"] for e in excluded)),
        excluded_events=len(excluded_events), excluded_event_reasons=dict(Counter(e["reason"] for e in excluded_events)),
        unrepresented_events=len(unrepresented), unrepresented_kinds=dict(Counter(e["kind"] for e in unrepresented)),
        original28_now_candidate_covered=sum(bool(e["candidate_rows"]) for e in original28),
        original28_now_legal_bags=sum(e["local_bag_present"] for e in original28),
        folds=10, training_runs=0, model_inference_calls=0, scoring_runs=0)
    assert counts["maximum_candidates_per_video"] == 768
    assert counts["bag_member_rows"]+counts["background_rows"]+counts["excluded_rows"] == len(index)
    assert all(sha(ROOT / name) == digest for name,digest in source_sha.items())
    save(output / "manifest.json", dict(schema="dense_native121_center_events.v1", counts=counts,
        protocol_sha256=sha(protocol_path), input_sha256=input_sha, source_sha256=source_sha,
        output_sha256={name:sha(output/name) for name in ("features.npz", "index.jsonl", "windows.json", "supervision.json", "folds.json")},
        feature_method="Full build_inputs121; no cached sparse window or feature substitution",
        pool_diagnostics=diagnostics, original28_coverage=original28,
        limitations="Availability and supervision counts only, not model recovery, accuracy or FPS.",
        protected33_used=False, public15_used=False))
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=EXP / "runs/dataset_v001")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        completed=False, exit_code=None, training_runs=0, model_inference_calls=0, scoring_runs=0)
    tick = time.perf_counter()
    def log(value):
        line = json.dumps(value, ensure_ascii=False)
        with (args.output/"console.log").open("a",encoding="utf-8") as stream:
            stream.write(line+"\n")
        print(line,flush=True)
    save(args.output / "run_status.json", status)
    try:
        status["counts"] = build(args.output, log)
        status.update(completed=True, exit_code=0)
        log(status["counts"])
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc())
        (args.output / "stderr.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-tick)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="utf-8")
