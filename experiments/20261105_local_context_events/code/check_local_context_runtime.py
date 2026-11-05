"""One cached121 runtime wiring check; no decoding, raw rebuilding, GT or scoring."""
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
PARENT = ROOT / "experiments/20261105_coverage_aware_events"
sys.path.insert(0, str(EXP / "versions/v001/participant/pingpang"))
from participant.local_context_v001 import runtime as shared
from participant.event_union_v001.runtime import combine_events

ARMS = ("expanded_local", "window_expanded_local_union", "local_context", "window_local_context_union")
PROBABILITY_FILES = {"expanded_local": "oof_local_probabilities.npy", "local_context": "oof_probabilities.npy"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group(rows, key, allowed):
    result = defaultdict(list)
    for row in rows:
        assert row[key] in allowed
        result[row[key]].append(row)
    return result


def event_key(event):
    return event["frame_id"], event["pts_seconds"], event["x"], event["y"]


def execute(dataset, training_run, output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset, training_run = dataset.resolve(), training_run.resolve()
    state = read(training_run / "run_status.json")
    assert state["completed"] and state["exit_code"] == 0 and state["fits_completed"] == 10
    native_receipt = PARENT / "analysis/runtime_replay_v001.json"
    native = read(native_receipt)
    assert native["passed"] and native["processed_videos"] == 121 and native["candidate_rows"] == 17028
    cache_paths = [dataset / name for name in ("index.jsonl", "windows.json", "folds.json", "features.npz")]
    for path in cache_paths:
        assert sha(path) == native["input_sha256"][path.relative_to(ROOT).as_posix()]
    allowed_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = set(read(allowed_path)["video_ids"])
    assert len(allowed) == 121
    index = lines(dataset / "index.jsonl")
    assert len(index) == 17028 and [row["row_index"] for row in index] == list(range(len(index)))
    indexed = group(index, "video_id", allowed)
    windows = group(read(dataset / "windows.json"), "video_id", allowed)
    with np.load(dataset / "features.npz", allow_pickle=False) as archive:
        sequence, summary = archive["sequence"], archive["summary"]
    expected_probabilities = {arm: np.load(training_run / name, allow_pickle=False)
                              for arm, name in PROBABILITY_FILES.items()}
    for values in expected_probabilities.values():
        assert values.shape == (len(index), 3) and np.isfinite(values).all()
    prediction_paths = {arm: training_run / "evaluation" / arm / "predictions.json" for arm in ARMS}
    expected = {arm: group(read(path), "clip_id", allowed) for arm, path in prediction_paths.items()}
    fixed_window_path = ROOT / "experiments/20261104_event_presence_location/runs/lofo_v001/evaluation/window_events/predictions.json"
    fixed_window = group(read(fixed_window_path), "clip_id", allowed)
    original_run = ROOT / "experiments/20261104_event_decision_rebuild/runs/lofo_v001"
    actual_probabilities = {arm: np.empty_like(values) for arm, values in expected_probabilities.items()}
    original_build = shared.build_inputs
    build_calls = 0

    def no_rebuild(*args, **kwargs):
        nonlocal build_calls
        build_calls += 1
        raise AssertionError("This cached wiring check must not rebuild native features")

    shared.build_inputs = no_rebuild
    details, emitted, assets, checked = [], [], [], set()
    try:
        for fold in read(dataset / "folds.json")["folds"]:
            folder = training_run / "folds" / f"{fold['fold_id']:02d}"
            original_folder = original_run / "folds" / f"{fold['fold_id']:02d}"
            weights, stats = folder / "model.pt", folder / "normalization.json"
            old_weights, old_stats = original_folder / "model.pt", original_folder / "normalization.json"
            receipt, old_receipt = read(folder / "fit_result.json"), read(original_folder / "fit_result.json")
            assert sha(weights) == receipt["model_sha256"] and sha(stats) == receipt["normalization_sha256"]
            assert sha(old_weights) == old_receipt["model_sha256"] and sha(old_stats) == old_receipt["normalization_sha256"]
            assert sha(stats) == sha(old_stats)
            membership_path = original_folder / "membership.json"
            assert sha(membership_path) == old_receipt["membership_sha256"]
            assert receipt["old_model_sha256"] == sha(old_weights)
            assert receipt["old_normalization_sha256"] == sha(old_stats)
            assert receipt["old_membership_sha256"] == sha(membership_path)
            old_fold = read(membership_path)["fold"]
            assert set(old_fold["train_video_ids"]) == set(fold["train_video_ids"])
            assert set(old_fold["held_out_video_ids"]) == set(fold["held_out_video_ids"])
            assert set(fold["train_video_ids"]).isdisjoint(fold["held_out_video_ids"])
            assert set(fold["train_video_ids"]) | set(fold["held_out_video_ids"]) == allowed
            runtime = shared.Runtime(weights, stats)
            old_state = torch.load(old_weights, map_location="cpu", weights_only=True)["model_state_dict"]
            current_state = runtime.model.local.state_dict()
            frozen_base_exact = current_state.keys() == old_state.keys() and all(
                torch.equal(value, old_state[key]) for key, value in current_state.items())
            assert frozen_base_exact
            paths = (weights, stats, folder / "fit_result.json", old_weights, old_stats,
                     original_folder / "fit_result.json", membership_path)
            assets.append(dict(fold_id=fold["fold_id"], original_normalization_bytes_exact=True,
                               frozen_base_parameters_exact=frozen_base_exact,
                               source_membership_exact=True,
                               original_oof_reference_rows=old_receipt["held_out_rows"],
                               original_oof_probability_max_abs_diff=receipt["original_oof_probability_max_abs_diff"],
                               sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in paths}))
            for vid in sorted(fold["held_out_video_ids"]):
                assert vid not in checked
                rows = [row["row_index"] for row in indexed[vid]]
                remap = {row: i for i, row in enumerate(rows)}
                pool = [{key: value for key, value in row.items() if key not in ("row_index", "camera_family")}
                        for row in indexed[vid]]
                local_windows = [dict(window, window_index=i,
                                      center_row_index=remap[window["center_row_index"]],
                                      member_rows=[remap[row] for row in window["member_rows"]])
                                 for i, window in enumerate(windows[vid])]
                tick = time.perf_counter()
                actual = runtime.predict_from_inputs(pool, sequence[rows], summary[rows], local_windows,
                                                     dict(video_id=vid, input_scope="Parent native-verified feature cache"))
                probabilities = dict(expanded_local=actual["expanded_local_probabilities"],
                                     local_context=actual["probabilities"])
                branches = dict(expanded_local=actual["expanded_local_events"], local_context=actual["events"])
                branches["window_expanded_local_union"] = combine_events(branches["expanded_local"], fixed_window[vid])
                branches["window_local_context_union"] = combine_events(branches["local_context"], fixed_window[vid])
                elapsed = time.perf_counter() - tick
                differences = {}
                for arm, values in probabilities.items():
                    assert values.shape == (len(rows), 3) and np.isfinite(values).all()
                    actual_probabilities[arm][rows] = values
                    differences[arm] = float(np.max(np.abs(values - expected_probabilities[arm][rows]))) if rows else 0.
                exact = {arm: [event_key(event) for event in branches[arm]] ==
                              [event_key(event) for event in expected[arm][vid]] for arm in ARMS}
                details.append(dict(video_id=vid, fold_id=fold["fold_id"], candidates=len(rows),
                                    windows=len(local_windows), all_candidates_scored=all(len(p) == len(rows) for p in probabilities.values()),
                                    selected_frame_pts_xy_exact=exact, maximum_probability_differences=differences,
                                    build_inputs_calls=actual["build_inputs_calls"], runtime_seconds=elapsed,
                                    output_counts={arm: len(branches[arm]) for arm in ARMS}))
                emitted.append(dict(video_id=vid, **branches))
                checked.add(vid)
    finally:
        shared.build_inputs = original_build
    numerical_passed = all(difference <= 2e-6 for row in details for difference in row["maximum_probability_differences"].values())
    semantic_passed = checked == allowed and all(all(row["selected_frame_pts_xy_exact"].values()) for row in details)
    wiring_passed = build_calls == 0 and all(row["all_candidates_scored"] and row["build_inputs_calls"] == 0 for row in details)
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for item in emitted:
            stream.write(json.dumps(item, allow_nan=False) + "\n")
    np.savez_compressed(output / "runtime_probabilities.npz", **actual_probabilities)
    sources = [Path(__file__)] + list((EXP / "versions/v001/participant/pingpang/participant/local_context_v001").glob("*.py"))
    inputs = [EXP / "protocol_v001.json", native_receipt, allowed_path, training_run / "run_status.json",
              fixed_window_path] + cache_paths + list(prediction_paths.values()) + [training_run / name for name in PROBABILITY_FILES.values()]
    report = dict(passed=numerical_passed and semantic_passed and wiring_passed,
                  numerical_gate_passed=numerical_passed, semantic_outputs_exact=semantic_passed,
                  cached_wiring_passed=wiring_passed, processed_videos=len(checked),
                  candidate_rows=sum(row["candidates"] for row in details),
                  window_rows=sum(row["windows"] for row in details),
                  selected_frame_pts_xy_exact={arm: all(row["selected_frame_pts_xy_exact"][arm] for row in details) for arm in ARMS},
                  output_counts={arm: sum(row["output_counts"][arm] for row in details) for arm in ARMS},
                  probability_absolute_tolerance=2e-6,
                  maximum_probability_differences={arm: max(row["maximum_probability_differences"][arm] for row in details)
                                                   for arm in PROBABILITY_FILES},
                  zero_candidate_videos=[row["video_id"] for row in details if not row["candidates"]],
                  total_runtime_seconds=sum(row["runtime_seconds"] for row in details),
                  total_build_inputs_calls=build_calls, original_base_extra_forward_calls=0,
                  original8466_oof_check_scope="Reuse trainer fit_result comparison; no additional old-model forward",
                  original_oof_reference_rows=sum(asset["original_oof_reference_rows"] for asset in assets),
                  original_oof_reported_maximum_probability_difference=max(asset["original_oof_probability_max_abs_diff"] for asset in assets),
                  original_window_forward_calls=0, raw_native_replays=0,
                  union_scope="Deterministic combination with unchanged sparse WINDOW OOF outputs; no WINDOW forward or integrated deployment entry acceptance",
                  scope="One cached121 check of the new runtime normalization, frozen local encoding, context correction and selection; parent previously verified native inputs; no decoding, native feature/window rebuilding, GT or scoring; CPU subsystem duration is not complete FPS",
                  GT_read=False, scoring_runs=0, training_runs=0, public15_used=False, protected33_used=False, ssh=False,
                  videos=details, fold_assets=assets,
                  input_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in inputs},
                  source_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in sources},
                  predictions_sha256=sha(output / "predictions.jsonl"),
                  probabilities_sha256=sha(output / "runtime_probabilities.npz"))
    save(output / "report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PARENT / "runs/dataset_v001")
    parser.add_argument("--training-run", type=Path, default=EXP / "runs/lofo_v001")
    parser.add_argument("--output", type=Path, default=EXP / "runs/runtime_replay_v001")
    parser.add_argument("--summary", type=Path, default=EXP / "analysis/runtime_replay_v001.json")
    args = parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Preserve previous output")
    args.output.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv, completed=False, exit_code=1)
    save(args.output / "run_status.json", status)
    tick = time.perf_counter()
    try:
        report = execute(args.dataset, args.training_run, args.output)
        save(args.summary, report)
        status.update(completed=True, exit_code=0 if report["passed"] else 1)
        message = json.dumps({key: value for key, value in report.items()
                              if key not in ("videos", "fold_assets", "input_sha256", "source_sha256")})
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
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
