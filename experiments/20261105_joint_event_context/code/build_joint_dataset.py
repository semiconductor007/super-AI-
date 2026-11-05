"""Join existing event bags and complete-window labels without new perception."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
POLICY = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def relative(path):
    return path.resolve().relative_to(ROOT).as_posix()


def reference(path):
    return dict(path=relative(path), sha256=sha(path))


def build(output):
    protocol = read(EXP / "protocol.json")
    assert protocol["schema"] == "joint_local_window_event.v1"
    assert protocol["model"]["name"] == "JointEventModel" and protocol["inference"]["local_gate"] is False
    assert protocol["data"] == dict(development=121, source_folds=10, public15_used=False, protected33_used=False)
    local_dir = ROOT / protocol["inputs"]["candidate_dataset"]
    window_dir = ROOT / protocol["inputs"]["window_dataset"]
    local_manifest, window_manifest = read(local_dir / "manifest.json"), read(window_dir / "manifest.json")
    inputs = [EXP / "protocol.json", POLICY, local_dir / "manifest.json", window_dir / "manifest.json"]
    for directory, manifest in ((local_dir, local_manifest), (window_dir, window_manifest)):
        for name, digest in manifest["output_sha256"].items():
            source = directory / name
            assert sha(source) == digest, "Parent dataset changed: " + str(source)
            inputs.append(source)
    feature_path, index_path = local_dir / "features.npz", local_dir / "index.jsonl"
    assert reference(feature_path) == window_manifest["features"]
    assert reference(index_path) == window_manifest["index"]
    index = [json.loads(s) for s in index_path.read_text(encoding="utf-8-sig").splitlines() if s.strip()]
    allowed = set(read(POLICY)["video_ids"])
    assert len(index) == protocol["inputs"]["candidates"] == 8466 and len(allowed) == 121
    assert [r["row_index"] for r in index] == list(range(len(index)))
    assert {r["video_id"] for r in index} <= allowed
    local, context = read(local_dir / "supervision.json"), read(window_dir / "supervision.json")
    windows = read(window_dir / "windows.json")
    local_folds = read(local_dir / "folds.json")["folds"]
    context_folds = read(window_dir / "folds.json")["folds"]
    assert local["classes"] == context["classes"] == {"table_contact": 0, "racket_hit": 1, "background": 2}
    assert len(windows) == 8466 and len(local_folds) == len(context_folds) == 10
    assert [w["window_index"] for w in windows] == list(range(len(windows)))
    for w in windows:
        assert w["center_row_index"] in w["member_rows"]
        assert all(index[r]["video_id"] == w["video_id"] for r in w["member_rows"])
    by_event = {e["event_id"]: (i, e) for i, e in enumerate(context["events"])}
    assert len(by_event) == len(context["events"]) == 886
    assert set(by_event) <= {b["event_id"] for b in local["bags"]}
    events, used_local_rows, used_window_targets = [], set(), set()
    for i, bag in enumerate(local["bags"]):
        assert bag["bag_index"] == i and bag["video_id"] in allowed and bag["class_id"] in (0, 1)
        assert not used_local_rows.intersection(bag["indices"])
        used_local_rows.update(bag["indices"])
        wi, target = by_event.get(bag["event_id"], (None, None))
        positive_indices = [] if target is None else target["positive_window_indices"]
        actual_windows = []
        if target is not None:
            assert target["video_id"] == bag["video_id"] and target["class_id"] == bag["class_id"]
        for pi in positive_indices:
            p = context["positive_windows"][pi]
            assert pi not in used_window_targets
            used_window_targets.add(pi)
            assert p["event_id"] == bag["event_id"] and p["class_id"] == bag["class_id"]
            assert set(p["positive_rows"]) <= set(bag["indices"])
            assert set(p["positive_rows"]) <= set(windows[p["window_index"]]["member_rows"])
            actual_windows.append(p["window_index"])
        # A local event may span observation segments. It remains a bag of
        # alternatives, never a new window or a continuous input trajectory.
        segments = sorted({windows[r]["segment_id"] for r in bag["indices"]})
        events.append(dict(event_index=i, event_id=bag["event_id"], video_id=bag["video_id"],
            class_id=bag["class_id"], kind=bag["kind"], local_bag_index=i, local_rows=bag["indices"],
            frame_interval=bag["frame_interval"], pts_interval_seconds=bag["pts_interval_seconds"],
            window_event_index=wi, window_positive_indices=positive_indices, window_indices=actual_windows,
            has_joint_positive_window=bool(positive_indices), local_observation_segments=segments,
            crosses_reliable_segments=len(segments)>1))
    assert len(events) == 1076 and len(used_window_targets) == len(context["positive_windows"]) == 3292
    all_local = used_local_rows | set(local["background_indices"])
    all_window_indices = {p["window_index"] for p in context["positive_windows"]} | set(context["background_windows"])
    all_window = {r for wi in all_window_indices for r in windows[wi]["member_rows"]}
    legal = all_local | all_window
    assert len(legal) == 8051 and len(local["excluded_indices"]) == 415
    assert legal.isdisjoint(local["excluded_indices"]) and all_window <= all_local
    assert len(local["background_indices"]) == 5306 and len(context["background_windows"]) == 1748
    folds = []
    for old_fold, win_fold in zip(local_folds, context_folds):
        for name in ("fold_id", "held_out_family", "train_video_ids", "held_out_video_ids", "train_rows", "held_out_rows"):
            assert old_fold[name] == win_fold[name], "Source folds differ: " + name
        train, held = set(old_fold["train_video_ids"]), set(old_fold["held_out_video_ids"])
        assert train.isdisjoint(held) and train | held == allowed
        train_events = old_fold["train_bag_indices"]
        held_events = [e["event_index"] for e in events if e["video_id"] in held]
        assert train_events == [e["event_index"] for e in events if e["video_id"] in train]
        train_positive = [pi for ei in train_events for pi in events[ei]["window_positive_indices"]]
        train_window_events = [events[ei]["window_event_index"] for ei in train_events if events[ei]["has_joint_positive_window"]]
        assert sorted(train_window_events) == sorted(win_fold["train_event_indices"])
        train_window_events = win_fold["train_event_indices"]
        positive_windows = [context["positive_windows"][pi]["window_index"] for pi in train_positive]
        supervised_windows = sorted(set(positive_windows) | set(win_fold["train_background_windows"]))
        local_rows = {r for ei in train_events for r in events[ei]["local_rows"]} | set(old_fold["train_background_indices"])
        window_rows = {r for wi in supervised_windows for r in windows[wi]["member_rows"]}
        norm_rows = sorted(local_rows | window_rows)
        assert set(norm_rows) <= set(old_fold["train_rows"]) and not set(norm_rows) & set(old_fold["held_out_rows"])
        assert all(index[r]["video_id"] in train for r in norm_rows)
        folds.append(dict(old_fold, train_joint_event_indices=train_events, held_out_joint_event_indices=held_events,
            train_window_event_indices=train_window_events, train_positive_window_indices=train_positive,
            train_background_windows=win_fold["train_background_windows"],
            held_out_window_indices=win_fold["held_out_window_indices"],
            training_supervised_window_indices=supervised_windows, normalization_rows=norm_rows,
            normalization_membership_sha256=hashlib.sha256(json.dumps(norm_rows,separators=(",", ":")).encode("ascii")).hexdigest()))
    for name, source in (("local_supervision.json", local_dir / "supervision.json"),
                         ("window_supervision.json", window_dir / "supervision.json"),
                         ("windows.json", window_dir / "windows.json")):
        shutil.copyfile(source, output / name)
        assert sha(output / name) == sha(source)
    save(output / "events.json", events)
    save(output / "folds.json", dict(folds=folds,
        normalization="Union of local bag/background rows and legal joint-window members from outer-training sources only",
        source_folds_unchanged=True))
    cross = [e for e in events if e["crosses_reliable_segments"]]
    counts = dict(videos=121, candidates=8466, windows=8466, physical_events=len(events),
        local_events_by_class=dict(Counter(e["class_id"] for e in events)),
        joint_events=len(by_event), joint_events_by_class=dict(Counter(e["class_id"] for e in events if e["has_joint_positive_window"])),
        local_only_events=len(events)-len(by_event), local_only_events_by_class=dict(Counter(e["class_id"] for e in events if not e["has_joint_positive_window"])),
        local_positive_candidate_rows=len(used_local_rows), local_background_rows=5306,
        joint_positive_windows=3292, joint_background_windows=1748,
        joint_supervised_member_rows=len(all_window), normalization_full_development_union=len(legal), excluded_rows=415,
        cross_segment_local_bags=len(cross), cross_segment_classes=dict(Counter(e["class_id"] for e in cross)),
        cross_segment_with_joint_windows=sum(e["has_joint_positive_window"] for e in cross),
        folds=10, source_folds_unchanged=True,
        zero_candidate_video_ids=sorted(allowed-{r["video_id"] for r in index}))
    assert counts["cross_segment_local_bags"] == 32 and counts["cross_segment_with_joint_windows"] == 0
    artifacts = {name: output / filename for name, filename in (
        ("local_supervision", "local_supervision.json"), ("window_supervision", "window_supervision.json"),
        ("windows", "windows.json"), ("events", "events.json"), ("folds", "folds.json"))}
    manifest = dict(schema="joint_local_window_dataset.v1", counts=counts,
        features=reference(feature_path), index=reference(index_path),
        **{name:reference(path) for name,path in artifacts.items()},
        protocol_sha256=sha(EXP / "protocol.json"),
        input_sha256={relative(p):sha(p) for p in sorted(set(inputs))},
        output_sha256={p.name:sha(p) for p in artifacts.values()},
        source_sha256={relative(Path(__file__)):sha(Path(__file__))},
        interface=dict(events="Top-level list indexed in original local bag order; event_id joins physical labels",
            window_positive_indices="Indices into window_supervision.positive_windows, not global windows",
            window_indices="Actual indices into windows.json, from each positive target's window_index",
            train_joint_event_indices="Indices into events.json; original train_bag_indices retained",
            train_window_event_indices="Indices into window_supervision.events; original window-source fold membership",
            normalization_rows="Precomputed union for each outer training fold; recompute before fitting",
            source_paths="All manifest path fields relative to workspace ROOT; parent features/index are referenced, not copied"),
        public15_used=False, protected33_used=False, new_model_calls=0, training_runs=0, scoring_runs=0,
        GT_modified=False, windows_modified=False, candidate_features_recomputed=False)
    save(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/dataset_v001")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing data; choose a new output")
    args.output.mkdir(parents=True)
    tick = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  task="union_diagnosis/joint_dataset", completed=False, exit_code=1)
    save(args.output / "run_status.json", status)
    try:
        manifest = build(args.output)
        summary = dict(completed=True, manifest=reference(args.output / "manifest.json"),
            counts=manifest["counts"], interface=manifest["interface"],
            inputs=manifest["input_sha256"], source_sha256=manifest["source_sha256"],
            folds=[dict(fold_id=f["fold_id"], held_out_family=f["held_out_family"],
                local_events=len(f["train_joint_event_indices"]), joint_events=len(f["train_window_event_indices"]),
                local_background=len(f["train_background_indices"]), joint_background=len(f["train_background_windows"]),
                normalization_rows=len(f["normalization_rows"]), normalization_membership_sha256=f["normalization_membership_sha256"])
                for f in read(args.output / "folds.json")["folds"]],
            public15_used=False, protected33_used=False, training_runs=0, model_calls=0, scoring_runs=0,
            GT_modified=False, windows_modified=False, candidate_features_recomputed=False)
        save(EXP / "analysis/dataset_v001.json", summary)
        status.update(completed=True, exit_code=0)
        message = json.dumps(manifest["counts"], ensure_ascii=False)
        (args.output / "console.log").write_text(message + "\n", encoding="utf-8")
        print(message, flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        (args.output / "console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-tick)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
