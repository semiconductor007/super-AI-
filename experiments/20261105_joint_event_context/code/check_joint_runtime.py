"""Replay native121 through the standalone joint runtime; no GT or scoring."""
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
sys.path.insert(0, str(EXP / "versions/v001/participant/pingpang"))
from participant.event_joint_v001 import runtime as runtime_module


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


def candidate_key(row):
    return (row["candidate_id"], row["native_frame"], row["native_pts_seconds"],
            row["center_observation"]["x"], row["center_observation"]["y"])


def event_key(row):
    frame = row["native_frame_id"] if "native_frame_id" in row else row["frame_id"]
    return frame, row["pts_seconds"], row["x"], row["y"]


def execute(dataset, training_run, output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset, training_run, output = dataset.resolve(), training_run.resolve(), output.resolve()
    status = read(training_run / "run_status.json")
    assert status["completed"] and status["exit_code"] == 0 and status["fits_completed"] == 10
    manifest = read(dataset / "manifest.json")
    index_path = ROOT / manifest["index"]["path"]
    assert sha(index_path) == manifest["index"]["sha256"]
    index = lines(index_path)
    allow_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(read(allow_path)["video_ids"])
    source = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
    videos = {r["clip_id"]: r for r in read(source / "videos.json")["clips"]}
    assert len(allowed) == 121 and set(videos) == allowed
    observations = group(lines(source / "observations.jsonl"), "video_id", allowed)
    originals = group(lines(source / "candidates.jsonl"), "video_id", allowed)
    indexed = group(index, "video_id", allowed)
    expected_windows = group(read(dataset / "windows.json"), "video_id", allowed)
    presence = np.load(training_run / "oof_presence_probabilities.npy", allow_pickle=False)
    location = np.load(training_run / "oof_location_logits.npy", allow_pickle=False)
    local = torch.softmax(torch.from_numpy(np.load(training_run / "oof_local_logits.npy", allow_pickle=False)), -1).numpy()
    predictions_path = training_run / "evaluation/joint_events/predictions.json"
    expected = group(read(predictions_path), "clip_id", allowed)
    checked, results, emitted, fold_assets = set(), [], [], []
    actual_build_inputs = runtime_module.build_inputs
    build_calls = 0
    def counted_build(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        return actual_build_inputs(*args, **kwargs)
    runtime_module.build_inputs = counted_build
    for fold in read(dataset / "folds.json")["folds"]:
        folder = training_run / "folds" / f"{fold['fold_id']:02d}"
        receipt = read(folder / "fit_result.json")
        weights, stats = folder / "model.pt", folder / "normalization.json"
        assert sha(weights) == receipt["model_sha256"]
        assert sha(stats) == receipt["normalization_sha256"]
        fold_assets.append(dict(fold_id=fold["fold_id"], assets={p.relative_to(ROOT).as_posix():sha(p) for p in (weights,stats)}))
        runtime = runtime_module.Runtime(weights, stats)
        for vid in sorted(fold["held_out_video_ids"]):
            assert vid not in checked and vid not in fold["train_video_ids"]
            previous_calls = build_calls
            tick = time.perf_counter()
            actual = runtime.predict(videos[vid], observations[vid], originals[vid])
            elapsed = time.perf_counter()-tick
            rows = [r["row_index"] for r in indexed[vid]]
            wids = [w["window_index"] for w in expected_windows[vid]]
            candidate_equal = [candidate_key(r) for r in actual["candidates"]] == [candidate_key(r) for r in indexed[vid]]
            def window_key(window, pool):
                return (window["window_id"], window["center_frame"], window["start_time"], window["end_time"],
                        tuple(pool[i]["candidate_id"] for i in window["member_rows"]))
            windows_equal = ([window_key(w,actual["candidates"]) for w in actual["windows"]] ==
                             [window_key(w,index) for w in expected_windows[vid]])
            diff = dict(presence=float(np.max(np.abs(actual["presence_probabilities"]-presence[wids]))) if rows else 0.,
                location=float(np.max(np.abs(actual["location_logits"]-location[rows]))) if rows else 0.,
                local_probability=float(np.max(np.abs(actual["local_probabilities"]-local[rows]))) if rows else 0.)
            exact = [event_key(r) for r in actual["events"]] == [event_key(r) for r in expected[vid]]
            results.append(dict(video_id=vid,fold_id=fold["fold_id"],candidates=len(rows),windows=len(wids),
                candidate_frame_pts_xy_exact=candidate_equal,windows_exact=windows_equal,
                all_local_candidates_scored=len(actual["local_probabilities"])==len(rows),
                maximum_absolute_differences=diff,selected_frame_pts_xy_exact=exact,
                output_count=len(actual["events"]),build_inputs_calls=build_calls-previous_calls,runtime_seconds=elapsed))
            emitted.append(dict(video_id=vid,events=actual["events"]))
            checked.add(vid)
    runtime_module.build_inputs = actual_build_inputs
    passed = checked==allowed and all(r["candidate_frame_pts_xy_exact"] and r["windows_exact"] and
        r["all_local_candidates_scored"] and r["maximum_absolute_differences"]["presence"]<=2e-6 and
        r["maximum_absolute_differences"]["location"]<=2e-5 and r["selected_frame_pts_xy_exact"] and
        r["build_inputs_calls"]==1 for r in results)
    with (output / "predictions.jsonl").open("w",encoding="utf-8") as stream:
        for row in emitted:
            stream.write(json.dumps(row,allow_nan=False)+"\n")
    inputs = [index_path,allow_path,dataset / "manifest.json",dataset / "folds.json",dataset / "windows.json",
        source / "videos.json",source / "observations.jsonl",source / "candidates.jsonl",training_run / "run_status.json",
        predictions_path,training_run / "oof_presence_probabilities.npy",training_run / "oof_location_logits.npy",
        training_run / "oof_local_logits.npy"]
    sources = [Path(__file__)]+list((EXP / "versions/v001/participant/pingpang/participant/event_joint_v001").glob("*.py"))
    report = dict(passed=passed,processed_videos=len(checked),candidates=sum(r["candidates"] for r in results),
        windows=sum(r["windows"] for r in results),output_count=sum(r["output_count"] for r in results),
        all_candidate_frame_pts_xy_exact=all(r["candidate_frame_pts_xy_exact"] for r in results),
        all_windows_exact=all(r["windows_exact"] for r in results),
        all_local_candidates_scored=all(r["all_local_candidates_scored"] for r in results),
        all_selected_frame_pts_xy_exact=all(r["selected_frame_pts_xy_exact"] for r in results),
        presence_absolute_tolerance=2e-6,location_absolute_tolerance=2e-5,
        maximum_absolute_differences={k:max(r["maximum_absolute_differences"][k] for r in results)
                                      for k in ("presence","location","local_probability")},
        total_build_inputs_calls=build_calls,total_runtime_seconds=sum(r["runtime_seconds"] for r in results),
        zero_candidate_videos=[r["video_id"] for r in results if not r["candidates"]],
        GT_read=False,scoring_runs=0,training_runs=0,protected33_used=False,public15_used=False,
        scope="Original native cache through pool/features/windows and joint model; excludes detector/decoding, not complete FPS",
        videos=results,fold_assets=fold_assets,input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},predictions_sha256=sha(output / "predictions.jsonl"))
    save(output / "report.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset",type=Path,default=EXP / "runs/dataset_v001")
    parser.add_argument("--training-run",type=Path,default=EXP / "runs/lofo_v001")
    parser.add_argument("--output",type=Path,default=EXP / "runs/runtime_replay_v001")
    parser.add_argument("--summary",type=Path,default=EXP / "analysis/runtime_replay_v001.json")
    args=parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Preserve previous outputs")
    args.output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1)
    save(args.output / "run_status.json",status)
    started=time.perf_counter()
    try:
        report=execute(args.dataset,args.training_run,args.output)
        save(args.summary,report)
        status.update(completed=True,exit_code=0 if report["passed"] else 1)
        message=json.dumps({k:v for k,v in report.items() if k not in ("videos","fold_assets","input_sha256","source_sha256")})
        (args.output / "console.log").write_text(message+"\n",encoding="utf-8")
        print(message,flush=True)
    except BaseException:
        status["error"]=traceback.format_exc()
        (args.output / "console.log").write_text(status["error"],encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-started)
        save(args.output / "run_status.json",status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
