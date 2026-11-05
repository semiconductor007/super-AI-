"""One original-native121 runtime replay against held-source fusion OOF."""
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

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
OLD=ROOT / "experiments/20261104_event_decision_rebuild"
WINDOW=ROOT / "experiments/20261104_event_presence_location"
sys.path.insert(0,str(EXP / "versions/v001/participant/pingpang"))
from participant.event_disagreement_v001 import runtime as shared


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def group(rows,key,allowed):
    result=defaultdict(list)
    for row in rows:
        assert row[key] in allowed
        result[row[key]].append(row)
    return result


def candidate_key(row):
    return (row["candidate_id"],row["native_frame"],row["native_pts_seconds"],
            row["center_observation"]["x"],row["center_observation"]["y"])


def event_key(row):
    return row["frame_id"],row["pts_seconds"],row["x"],row["y"]


def window_key(window,pool):
    return (window["window_id"],window["center_frame"],window["start_time"],window["end_time"],
            tuple(pool[i]["candidate_id"] for i in window["member_rows"]))


def execute(training_run,output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    old_run,window_run=OLD / "runs/lofo_v001",WINDOW / "runs/lofo_v001"
    training_run=training_run.resolve()
    inputs=[training_run / "run_status.json",EXP / "fusion_protocol_v001.json",
        OLD / "runs/dataset_v002/index.jsonl",OLD / "runs/dataset_v002/folds.json",
        WINDOW / "runs/dataset_v001/windows.json"]
    for run in (old_run,window_run,training_run):
        state=read(run / "run_status.json")
        assert state["completed"] and state["exit_code"]==0
    assert read(training_run / "run_status.json")["fits_completed"]==10
    zero=EXP / "analysis/zero_residual_v001.json"
    assert read(zero)["passed"]
    source=ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
    allowed_path=ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed=set(read(allowed_path)["video_ids"])
    videos={r["clip_id"]:r for r in read(source / "videos.json")["clips"]}
    assert len(allowed)==121 and set(videos)==allowed
    index=lines(OLD / "runs/dataset_v002/index.jsonl")
    indexed=group(index,"video_id",allowed)
    observations=group(lines(source / "observations.jsonl"),"video_id",allowed)
    originals=group(lines(source / "candidates.jsonl"),"video_id",allowed)
    expected_windows=group(read(WINDOW / "runs/dataset_v001/windows.json"),"video_id",allowed)
    old=np.load(old_run / "oof_probabilities.npy",allow_pickle=False)
    presence=np.load(window_run / "oof_presence_probabilities.npy",allow_pickle=False)
    location=np.load(window_run / "oof_location_logits.npy",allow_pickle=False)
    fusion=np.load(training_run / "oof_probabilities.npy",allow_pickle=False)
    evidence_path=EXP / "runs/zero_residual_v001/features.npz"
    assert sha(evidence_path)==read(zero)["features_npz"]["sha256"]
    with np.load(evidence_path,allow_pickle=False) as evidence:
        features,base=evidence["features"],evidence["base_logits"]
    predictions=training_run / "evaluation/residual_fusion/predictions.json"
    expected=group(read(predictions),"clip_id",allowed)
    inputs += [allowed_path,zero,evidence_path,source / "videos.json",source / "observations.jsonl",
        source / "candidates.jsonl",old_run / "oof_probabilities.npy",window_run / "oof_presence_probabilities.npy",
        window_run / "oof_location_logits.npy",training_run / "oof_probabilities.npy",predictions]
    original_build=shared.build_inputs
    build_calls=0
    def counted(*args,**kwargs):
        nonlocal build_calls
        build_calls+=1
        return original_build(*args,**kwargs)
    shared.build_inputs=counted
    checked,details,emitted,fold_assets=set(),[],[],[]
    for fold in read(OLD / "runs/dataset_v002/folds.json")["folds"]:
        paths=[]
        for run in (old_run,window_run,training_run):
            folder=run / "folds" / f"{fold['fold_id']:02d}"
            receipt=read(folder / "fit_result.json")
            weights,stats=folder / "model.pt",folder / "normalization.json"
            assert sha(weights)==receipt["model_sha256"] and sha(stats)==receipt["normalization_sha256"]
            paths.extend([weights,stats])
        fold_assets.append(dict(fold_id=fold["fold_id"],assets={p.relative_to(ROOT).as_posix():sha(p) for p in paths}))
        runtime=shared.Runtime(*paths)
        for vid in sorted(fold["held_out_video_ids"]):
            assert vid not in checked and vid not in fold["train_video_ids"]
            before=build_calls
            tick=time.perf_counter()
            actual=runtime.predict(videos[vid],observations[vid],originals[vid])
            elapsed=time.perf_counter()-tick
            rows=[r["row_index"] for r in indexed[vid]]
            wids=[w["window_index"] for w in expected_windows[vid]]
            pairs=dict(old=(actual["old_probabilities"],old[rows]),
                presence=(actual["presence_probabilities"],presence[wids]),
                location=(actual["location_logits"],location[rows]),
                fusion_probability=(actual["probabilities"],fusion[rows]),
                features=(actual["features"],features[rows]),base_logits=(actual["base_logits"],base[rows]))
            diffs={k:float(np.max(np.abs(a-b))) if len(a) else 0. for k,(a,b) in pairs.items()}
            details.append(dict(video_id=vid,fold_id=fold["fold_id"],candidates=len(rows),windows=len(wids),
                candidate_frame_pts_xy_exact=[candidate_key(r) for r in actual["candidates"]]==[candidate_key(r) for r in indexed[vid]],
                windows_exact=[window_key(w,actual["candidates"]) for w in actual["windows"]]==[window_key(w,index) for w in expected_windows[vid]],
                all_candidates_scored=len(actual["probabilities"])==len(rows),
                selected_frame_pts_xy_exact=[event_key(r) for r in actual["events"]]==[event_key(r) for r in expected[vid]],
                output_count=len(actual["events"]),maximum_absolute_differences=diffs,
                build_inputs_calls=build_calls-before,runtime_seconds=elapsed))
            emitted.append(dict(video_id=vid,events=actual["events"]))
            checked.add(vid)
    shared.build_inputs=original_build
    tolerances=dict(old=2e-6,presence=2e-6,location=2e-5,fusion_probability=2e-6)
    passed=checked==allowed and all(r["candidate_frame_pts_xy_exact"] and r["windows_exact"] and
        r["all_candidates_scored"] and r["selected_frame_pts_xy_exact"] and r["build_inputs_calls"]==1 and
        all(r["maximum_absolute_differences"][k]<=tol for k,tol in tolerances.items()) for r in details)
    with (output / "predictions.jsonl").open("w",encoding="utf-8") as stream:
        for item in emitted:
            stream.write(json.dumps(item,allow_nan=False)+"\n")
    sources=[Path(__file__)]+list((EXP / "versions/v001/participant/pingpang/participant/event_disagreement_v001").glob("*.py"))
    report=dict(passed=passed,processed_videos=len(checked),candidate_rows=sum(r["candidates"] for r in details),
        window_rows=sum(r["windows"] for r in details),output_count=sum(r["output_count"] for r in details),
        all_candidate_frame_pts_xy_exact=all(r["candidate_frame_pts_xy_exact"] for r in details),
        all_windows_exact=all(r["windows_exact"] for r in details),all_candidates_scored=all(r["all_candidates_scored"] for r in details),
        all_selected_frame_pts_xy_exact=all(r["selected_frame_pts_xy_exact"] for r in details),
        probability_and_location_absolute_tolerances=tolerances,
        maximum_absolute_differences={k:max(r["maximum_absolute_differences"][k] for r in details) for k in details[0]["maximum_absolute_differences"]},
        feature_base_differences="Diagnostic only, no additional numerical promotion gate",
        total_build_inputs_calls=build_calls,total_runtime_seconds=sum(r["runtime_seconds"] for r in details),
        zero_candidate_videos=[r["video_id"] for r in details if not r["candidates"]],videos=details,fold_assets=fold_assets,
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in inputs},source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        predictions_sha256=sha(output / "predictions.jsonl"),training_runs=0,scoring_runs=0,GT_read=False,
        protected33_used=False,public15_used=False,
        scope="Original cached native observations through shared extraction, frozen experts and residual decisions; excludes decoder/detector; not full FPS")
    save(output / "report.json",report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run",type=Path,default=EXP / "runs/fusion_lofo_v001")
    parser.add_argument("--output",type=Path,default=EXP / "runs/runtime_replay_v001")
    parser.add_argument("--summary",type=Path,default=EXP / "analysis/runtime_replay_v001.json")
    args=parser.parse_args()
    if args.output.exists() or args.summary.exists():
        raise FileExistsError("Preserve previous outputs")
    args.output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1)
    save(args.output / "run_status.json",status)
    tick=time.perf_counter()
    try:
        report=execute(args.training_run,args.output)
        save(args.summary,report)
        status.update(completed=True,exit_code=0 if report["passed"] else 1)
        message=json.dumps({k:v for k,v in report.items() if k not in ("videos","fold_assets","source_sha256","input_sha256")})
        (args.output / "console.log").write_text(message+"\n",encoding="utf-8")
        print(message,flush=True)
    except BaseException:
        status["error"]=traceback.format_exc()
        (args.output / "console.log").write_text(status["error"],encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        save(args.output / "run_status.json",status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")
    return status["exit_code"]


if __name__=="__main__":
    raise SystemExit(main())
