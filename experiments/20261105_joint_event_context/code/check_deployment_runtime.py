"""Load actual deployment assets and predict one allowed native stream; no GT."""
from datetime import datetime, timezone
import hashlib
import json
import math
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
Runtime = runtime_module.Runtime


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def main():
    out = EXP / "runs/deployment_runtime_compatibility_v002"
    out.mkdir(parents=True, exist_ok=False)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                  command=sys.argv, completed=False, exit_code=1)
    save(out / "run_status.json", status)
    start = time.perf_counter()
    try:
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        vid = "00_001"
        assert vid in read(ROOT / "experiments/20261102_research_foundation/data/development_videos.json")["video_ids"]
        new = EXP / "weights/event_joint_v001"
        assets = [new / "model.pt", new / "normalization.json"]
        runtime = Runtime(*assets)
        source = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
        video = next(r for r in read(source / "videos.json")["clips"] if r["clip_id"] == vid)
        def rows(name):
            return [r for r in map(json.loads, (source / name).read_text(encoding="utf-8").splitlines()) if r["video_id"] == vid]
        tick = time.perf_counter()
        original_build, build_calls = runtime_module.build_inputs, []
        def counted_build(*args, **kwargs):
            build_calls.append(1)
            return original_build(*args, **kwargs)
        runtime_module.build_inputs = counted_build
        try:
            result = runtime.predict(video, rows("observations.jsonl"), rows("candidates.jsonl"))
        finally:
            runtime_module.build_inputs = original_build
        elapsed = time.perf_counter()-tick
        assert result["candidates"] and len(build_calls) == 1
        assert len(result["local_probabilities"]) == len(result["windows"]) == len(result["candidates"])
        for name in ("local_probabilities", "presence_probabilities", "location_logits"):
            assert np.isfinite(result[name]).all()
        candidates = {(r["native_frame"], r["native_pts_seconds"], r["center_observation"]["x"], r["center_observation"]["y"])
                      for r in result["candidates"]}
        branches = dict(joint=result["events"])
        for events in branches.values():
            for event in events:
                fid, pts, x, y = event["frame_id"], event["pts_seconds"], event["x"], event["y"]
                assert 0 <= fid < video["frame_count"] and pts == video["pts_seconds"][fid]
                assert all(math.isfinite(v) for v in (pts,x,y)) and 0 <= x <= video["width"] and 0 <= y <= video["height"]
                assert (fid,pts,x,y) in candidates
        report = dict(passed=True, video_id=vid, deployment_weights_loaded_strictly=True,
            candidates=len(candidates), windows=len(result["windows"]),
            output_counts={name:len(events) for name,events in branches.items()},
            finite_scores=True, exact_native_frame_pts_xy=True, candidate_and_feature_build_calls=len(build_calls),
            load_filter_predict_seconds=elapsed,
            prior_attempt="runs/deployment_runtime_compatibility_v001: report writer expected union-only costs_seconds; joint prediction had completed; writer-only fix",
            GT_read=False, scoring_runs=0, training_runs=0, protected33_used=False, public15_used=False,
            scope="One development native cache with actual deployment assets; compatibility only, not quality or full-video speed",
            asset_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in assets},
            input_sha256={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (source / "videos.json",source / "observations.jsonl",source / "candidates.jsonl")},
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        save(out / "predictions.json", branches)
        save(out / "report.json", report)
        save(EXP / "analysis/deployment_runtime_compatibility_v001.json", report)
        status.update(completed=True, exit_code=0)
        message=json.dumps(report)
        (out / "console.log").write_text(message+"\n", encoding="utf-8")
        print(message, flush=True)
    except BaseException:
        status["error"]=traceback.format_exc()
        (out / "console.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        save(out / "run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="ascii")


if __name__ == "__main__":
    main()
