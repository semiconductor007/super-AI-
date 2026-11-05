"""Verify the shared runtime against three frozen OOF outputs without GT/scoring."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261104_event_presence_location"
OLD = ROOT / "experiments/20261104_event_decision_rebuild"
sys.path.insert(0, str(EXP / "versions/v001/participant/pingpang"))
from participant.event_union_v001 import runtime as shared


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def group(rows, key, allowed):
    grouped = defaultdict(list)
    for row in rows:
        assert row[key] in allowed
        grouped[row[key]].append(row)
    return grouped


def identity(row):
    return (row["candidate_id"], row["native_frame"], row["native_pts_seconds"],
            row["center_observation"]["x"], row["center_observation"]["y"])


def event_key(row):
    frame = row["native_frame_id"] if "native_frame_id" in row else row["frame_id"]
    return frame, row["pts_seconds"], row["x"], row["y"]


def execute(output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset = PARENT / "runs/dataset_v001"
    window_run = PARENT / "runs/lofo_v001"
    old_run = OLD / "runs/lofo_v001"
    inputs = [EXP / "protocol.json", dataset / "manifest.json", dataset / "folds.json",
              dataset / "windows.json"]
    for run in (window_run, old_run):
        state = read(run / "run_status.json")
        assert state["completed"] and state["exit_code"] == 0
        inputs.append(run / "run_status.json")
    manifest = read(dataset / "manifest.json")
    index_path = ROOT / manifest["index"]["path"]
    assert sha(index_path) == manifest["index"]["sha256"]
    index = lines(index_path)
    allow_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(read(allow_path)["video_ids"])
    source = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
    videos = {r["clip_id"]: r for r in read(source / "videos.json")["clips"]}
    assert len(allowed) == 121 and set(videos) == allowed
    inputs += [index_path, allow_path, source / "videos.json", source / "observations.jsonl", source / "candidates.jsonl"]
    observations = group(lines(source / "observations.jsonl"), "video_id", allowed)
    originals = group(lines(source / "candidates.jsonl"), "video_id", allowed)
    indexed = group(index, "video_id", allowed)
    expected_windows = group(read(dataset / "windows.json"), "video_id", allowed)
    old_probs = np.load(old_run / "oof_probabilities.npy", allow_pickle=False)
    presence = np.load(window_run / "oof_presence_probabilities.npy", allow_pickle=False)
    location = np.load(window_run / "oof_location_logits.npy", allow_pickle=False)
    inputs += [old_run / "oof_probabilities.npy", window_run / "oof_presence_probabilities.npy", window_run / "oof_location_logits.npy"]
    predicted_paths = dict(old=old_run / "evaluation/full_pool/predictions.json",
        window=window_run / "evaluation/window_events/predictions.json",
        union=PARENT / "runs/complete_union_v001/predictions.json")
    expected = {name: group(read(path), "clip_id", allowed) for name, path in predicted_paths.items()}
    inputs += list(predicted_paths.values())
    checked, results, emitted = set(), [], []
    fold_assets = []
    source_build = shared.build_inputs
    build_call_count = 0
    def counted_build(*args, **kwargs):
        nonlocal build_call_count
        build_call_count += 1
        return source_build(*args, **kwargs)
    shared.build_inputs = counted_build
    for fold in read(dataset / "folds.json")["folds"]:
        old_folder = old_run / "folds" / f"{fold['fold_id']:02d}"
        new_folder = window_run / "folds" / f"{fold['fold_id']:02d}"
        paths = []
        for folder in (old_folder, new_folder):
            receipt = read(folder / "fit_result.json")
            assert sha(folder / "model.pt") == receipt["model_sha256"]
            assert sha(folder / "normalization.json") == receipt["normalization_sha256"]
            paths.extend([folder / "model.pt", folder / "normalization.json"])
        fold_assets.append(dict(fold_id=fold["fold_id"], assets={p.relative_to(ROOT).as_posix(): sha(p) for p in paths}))
        runtime = shared.Runtime(*paths)
        for vid in sorted(fold["held_out_video_ids"]):
            assert vid not in checked and vid not in fold["train_video_ids"]
            before_calls = build_call_count
            tick = time.perf_counter()
            actual = runtime.predict(videos[vid], observations[vid], originals[vid])
            seconds = time.perf_counter()-tick
            rows = [r["row_index"] for r in indexed[vid]]
            wids = [w["window_index"] for w in expected_windows[vid]]
            candidate_equal = [identity(r) for r in actual["candidates"]] == [identity(r) for r in indexed[vid]]
            def window_key(window, pool):
                return (window["window_id"], window["center_frame"], window["start_time"], window["end_time"],
                        tuple(pool[i]["candidate_id"] for i in window["member_rows"]))
            windows_equal = ([window_key(w, actual["candidates"]) for w in actual["windows"]] ==
                             [window_key(w, index) for w in expected_windows[vid]])
            diffs = dict(old=float(np.max(np.abs(actual["old_probabilities"]-old_probs[rows]))) if rows else 0.,
                presence=float(np.max(np.abs(actual["presence_probabilities"]-presence[wids]))) if rows else 0.,
                location=float(np.max(np.abs(actual["location_logits"]-location[rows]))) if rows else 0.)
            branches = dict(old=actual["old_events"], window=actual["window_events"], union=actual["events"])
            exact = {name: [event_key(r) for r in events] == [event_key(r) for r in expected[name][vid]]
                     for name, events in branches.items()}
            origins_equal = ([(r["frame_id"], r["selected_model"], r["available_models"]) for r in branches["union"]] ==
                             [(r["frame_id"], r["selected_model"], r["available_models"]) for r in expected["union"][vid]])
            results.append(dict(video_id=vid, fold_id=fold["fold_id"], candidates=len(rows), windows=len(wids),
                candidate_frame_pts_xy_exact=candidate_equal, windows_exact=windows_equal,
                score_maximum_absolute_difference=diffs, selected_frame_pts_xy_exact=exact,
                union_branch_origins_exact=origins_equal, shared_input_build_calls=build_call_count-before_calls,
                output_counts={name: len(events) for name, events in branches.items()},
                runtime_seconds=seconds, costs_seconds=actual["costs_seconds"]))
            emitted.append(dict(video_id=vid, **branches))
            checked.add(vid)
    shared.build_inputs = source_build
    passed = checked == allowed and all(r["candidate_frame_pts_xy_exact"] and r["windows_exact"] and
        r["score_maximum_absolute_difference"]["old"] <= 2e-6 and
        r["score_maximum_absolute_difference"]["presence"] <= 2e-6 and
        r["score_maximum_absolute_difference"]["location"] <= 2e-5 and
        all(r["selected_frame_pts_xy_exact"].values()) and r["union_branch_origins_exact"] and
        r["shared_input_build_calls"] == 1 for r in results)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in emitted:
            stream.write(json.dumps(row, allow_nan=False)+"\n")
    source_paths = [Path(__file__)] + list((EXP / "versions/v001/participant/pingpang/participant/event_union_v001").glob("*.py"))
    report = dict(passed=passed, processed_videos=len(checked),
        selected_frame_pts_xy_exact={arm: all(r["selected_frame_pts_xy_exact"][arm] for r in results) for arm in expected},
        union_branch_origins_exact=all(r["union_branch_origins_exact"] for r in results),
        shared_input_build_calls=build_call_count,
        all_candidate_frame_pts_xy_exact=all(r["candidate_frame_pts_xy_exact"] for r in results),
        all_windows_exact=all(r["windows_exact"] for r in results),
        score_absolute_tolerances=dict(old=2e-6, presence=2e-6, location=2e-5),
        score_maximum_absolute_differences={key: max(r["score_maximum_absolute_difference"][key] for r in results)
                                            for key in ("old", "presence", "location")},
        output_counts={arm: sum(r["output_counts"][arm] for r in results) for arm in expected},
        zero_candidate_videos=[r["video_id"] for r in results if not r["candidates"]],
        total_runtime_seconds=sum(r["runtime_seconds"] for r in results),
        total_costs_seconds={k: sum(r["costs_seconds"][k] for r in results) for k in results[0]["costs_seconds"]},
        scope="Original cached observations through one shared pool/features build and both models/selection; excludes decoding and detector; not complete FPS",
        scoring_runs=0, training_runs=0, GT_read=False, protected33_used=False, public15_used=False,
        videos=results, fold_assets=fold_assets,
        input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs},
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths},
        predictions_sha256=sha(output / "predictions.jsonl"))
    save(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/runtime_replay_v001")
    parser.add_argument("--summary", type=Path, default=EXP / "analysis/runtime_replay_v001.json")
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Use fresh output paths; preserve prior runs")
    args.output.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                  command=sys.argv, completed=False, exit_code=1)
    save(args.output / "run_status.json", status)
    start = time.perf_counter()
    try:
        report = execute(args.output)
        save(args.summary, report)
        status.update(completed=True, exit_code=0 if report["passed"] else 1)
        brief = {k: v for k,v in report.items() if k not in ("videos", "fold_assets", "input_sha256", "source_sha256")}
        message = json.dumps(brief, ensure_ascii=False)
        (args.output / "console.log").write_text(message+"\n", encoding="utf-8")
        print(message, flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        (args.output / "console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="ascii")
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
