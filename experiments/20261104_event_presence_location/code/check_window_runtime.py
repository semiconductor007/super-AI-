"""Replay all held-out native streams through the deployable block, without GT."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP / "versions/v001/participant/pingpang"))
from participant.event_window_v001.runtime import Runtime


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def group(rows, key, allowed):
    out = defaultdict(list)
    for r in rows:
        assert r[key] in allowed
        out[r[key]].append(r)
    return out


def identity(r):
    return (r["candidate_id"], r["native_frame"], r["native_pts_seconds"],
            r["center_observation"]["x"], r["center_observation"]["y"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    start = time.perf_counter()
    status = read(args.training_run / "run_status.json")
    assert status["completed"] and status["exit_code"] == 0
    manifest = read(args.dataset / "manifest.json")
    index_path = ROOT / manifest["index"]["path"]
    assert sha(index_path) == manifest["index"]["sha256"]
    index = lines(index_path)
    allowed = set(read(ROOT / "experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
    source = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
    videos = {r["clip_id"]: r for r in read(source / "videos.json")["clips"]}
    assert len(allowed) == 121 and set(videos) == allowed
    observations = group(lines(source / "observations.jsonl"), "video_id", allowed)
    originals = group(lines(source / "candidates.jsonl"), "video_id", allowed)
    indexed = group(index, "video_id", allowed)
    expected_windows = group(read(args.dataset / "windows.json"), "video_id", allowed)
    presence = np.load(args.training_run / "oof_presence_probabilities.npy", allow_pickle=False)
    location = np.load(args.training_run / "oof_location_logits.npy", allow_pickle=False)
    final_path = args.training_run / "evaluation/window_events/predictions.json"
    final = group(read(final_path), "clip_id", allowed)
    checked, results = set(), []
    for fold in read(args.dataset / "folds.json")["folds"]:
        folder = args.training_run / "folds" / f"{fold['fold_id']:02d}"
        receipt = read(folder / "fit_result.json")
        assert sha(folder / "model.pt") == receipt["model_sha256"]
        assert sha(folder / "normalization.json") == receipt["normalization_sha256"]
        runtime = Runtime(folder / "model.pt", folder / "normalization.json")
        for vid in sorted(fold["held_out_video_ids"]):
            assert vid not in checked and vid not in fold["train_video_ids"]
            tick = time.perf_counter()
            actual = runtime.predict(videos[vid], observations[vid], originals[vid])
            seconds = time.perf_counter() - tick
            expected = indexed[vid]
            rows = [r["row_index"] for r in expected]
            wids = [w["window_index"] for w in expected_windows[vid]]
            candidate_equal = [identity(r) for r in actual["candidates"]] == [identity(r) for r in expected]
            def window_key(w, pool):
                return (w["window_id"], w["center_frame"], w["start_time"], w["end_time"],
                        tuple(pool[i]["candidate_id"] for i in w["member_rows"]))
            window_equal = ([window_key(w, actual["candidates"]) for w in actual["windows"]] ==
                            [window_key(w, index) for w in expected_windows[vid]])
            pdiff = float(np.max(np.abs(actual["presence_probabilities"] - presence[wids]))) if rows else 0.0
            ldiff = float(np.max(np.abs(actual["location_logits"] - location[rows]))) if rows else 0.0
            exact_events = ([(p["frame_id"], p["x"], p["y"]) for p in actual["events"]] ==
                            [(p["native_frame_id"], p["x"], p["y"]) for p in final[vid]])
            results.append(dict(video_id=vid, fold_id=fold["fold_id"], candidates=len(rows),
                windows=len(wids), candidate_frame_pts_xy_exact=candidate_equal, windows_exact=window_equal,
                maximum_presence_difference=pdiff, maximum_location_difference=ldiff,
                selected_frame_xy_exact=exact_events, runtime_seconds=seconds))
            checked.add(vid)
    passed = checked == allowed and all(r["candidate_frame_pts_xy_exact"] and r["windows_exact"] and
        r["maximum_presence_difference"] <= 2e-6 and r["maximum_location_difference"] <= 2e-5 and
        r["selected_frame_xy_exact"] for r in results)
    report = dict(passed=passed, completed_utc=datetime.now(timezone.utc).isoformat(),
        processed_videos=len(checked), presence_absolute_tolerance=2e-6, location_absolute_tolerance=2e-5,
        maximum_presence_difference=max(r["maximum_presence_difference"] for r in results),
        maximum_location_difference=max(r["maximum_location_difference"] for r in results),
        all_selected_frame_xy_exact=all(r["selected_frame_xy_exact"] for r in results),
        total_runtime_seconds=sum(r["runtime_seconds"] for r in results),
        wall_seconds=time.perf_counter()-start, zero_candidate_videos=[r["video_id"] for r in results if not r["candidates"]],
        scope="Original cached observations through pool/features/windows/model/selection; not complete video FPS",
        command=sys.argv, GT_read=False, scoring_runs=0, protected33_used=False, videos=results,
        input_sha256={str(p.resolve().relative_to(ROOT)): sha(p) for p in (index_path, args.dataset / "manifest.json", final_path,
            args.training_run / "oof_presence_probabilities.npy", args.training_run / "oof_location_logits.npy")})
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k not in ("videos", "input_sha256")}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
