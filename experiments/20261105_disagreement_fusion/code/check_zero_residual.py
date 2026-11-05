"""One label-free121 zero-residual identity check; no fitting or scoring."""
from collections import defaultdict
from datetime import datetime, timezone
import copy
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
from participant.event_disagreement_v001.features import FEATURE_NAMES, build_features, fit_statistics, transform
from participant.event_disagreement_v001.model import ResidualFusionModel
from participant.event_decision_v001.selection import select_events


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def event_key(event):
    return event["frame_id"], event["pts_seconds"], event["x"], event["y"]


def mechanism_checks():
    candidates = [dict(video_id="synthetic", candidate_id=f"synthetic:{i}", native_frame=i,
        native_pts_seconds=t, center_observation=dict(x=float(i),y=1.,conf=.9),sources=[])
        for i,t in enumerate((0.,.04,.12))]
    windows = [dict(window_index=i, window_id=f"synthetic:w{i}", center_frame=i, center_row_index=i,
        member_rows=([0,1] if i < 2 else [2]), start_time=(0. if i < 2 else .12),
        end_time=(.04 if i < 2 else .12)) for i in range(3)]
    old = np.array([[.8,.1,.1],[.1,.8,.1],[.1,.1,.8]])
    presence = np.array([[.9,.05,.05],[.7,.2,.1],[.1,.1,.8]])
    locations = np.array([[0.,1.],[2.,0.],[0.,0.]])
    features, base, evidence = build_features(candidates,windows,old,presence,locations)
    changed, _, _ = build_features(candidates,windows,old,presence,np.zeros_like(locations))
    # The gap leaves row2 with no nearby selected event despite absolute proximity.
    nearest_respects_members = np.array_equal(features[2,17:21], np.zeros(4))
    separate_presence = np.array_equal(features[:,:9],changed[:,:9])
    strongest = evidence["strongest_window_indices"] == [0,0,2]
    expected_location = np.array([[-2.,0.,0.,-.5,0.],[0.,-1.,1.,0.,.5],[0.,0.,1.,0.,0.]])
    location_semantics = np.allclose(features[:,9:14],expected_location,atol=1e-15,rtol=0)
    translated, moved_windows = copy.deepcopy(candidates), copy.deepcopy(windows)
    for candidate in translated:
        candidate["video_id"]="renamed"
        candidate["candidate_id"]="renamed:"+str(candidate["native_frame"]+100)
        candidate["native_frame"] += 100
        candidate["native_pts_seconds"] += 10.
    for window in moved_windows:
        window["center_frame"] += 100
        window["start_time"] += 10.
        window["end_time"] += 10.
    moved, _, _ = build_features(translated,moved_windows,old,presence,locations)
    no_identity_or_absolute_time = np.allclose(features,moved,atol=1e-12,rtol=0)
    stats=fit_statistics(np.full((3,26),.3))
    constant_ok = len(stats["constant_features"])==26 and stats["std"]==[1.]*26
    # A non-union candidate remains selectable by a learned residual.
    promoted=base.copy()
    promoted[2]=[4.,0.,0.]
    probabilities=torch.softmax(torch.from_numpy(promoted),-1).numpy()
    all_candidates_available=2 in [event["frame_id"] for event in select_events(candidates,probabilities)]
    model=ResidualFusionModel()
    parameter_count=sum(p.numel() for p in model.parameters())
    residual=model(torch.from_numpy(transform(features,dict(feature_names=FEATURE_NAMES,mean=[0.]*26,std=[1.]*26))))
    return dict(parameter_count=parameter_count,parameter_count_483=parameter_count==483,
        zero_initial_residual=bool(torch.equal(residual,torch.zeros_like(residual))),
        nearest_respects_reliable_members=nearest_respects_members,location_and_presence_separate=separate_presence,
        strongest_covering_window=strongest,location_semantics=location_semantics,
        no_identity_or_absolute_time=no_identity_or_absolute_time,constant_normalization=constant_ok,
        non_union_candidate_selectable=all_candidates_available)


def execute(output):
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.manual_seed(20261103)
    paths = dict(index=ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002/index.jsonl",
        windows=ROOT / "experiments/20261104_event_presence_location/runs/dataset_v001/windows.json",
        old=ROOT / "experiments/20261104_event_decision_rebuild/runs/lofo_v001/oof_probabilities.npy",
        presence=ROOT / "experiments/20261104_event_presence_location/runs/lofo_v001/oof_presence_probabilities.npy",
        location=ROOT / "experiments/20261104_event_presence_location/runs/lofo_v001/oof_location_logits.npy",
        predictions=ROOT / "experiments/20261104_event_presence_location/runs/complete_union_v001/predictions.json",
        allowed=ROOT / "experiments/20261102_research_foundation/data/development_videos.json")
    allowed=set(read(paths["allowed"])["video_ids"])
    index=[json.loads(line) for line in paths["index"].read_text(encoding="utf-8").splitlines() if line]
    windows=read(paths["windows"])
    old, presence, location = [np.load(paths[key],allow_pickle=False) for key in ("old","presence","location")]
    grouped, grouped_windows, expected = defaultdict(list), defaultdict(list), defaultdict(list)
    for row in index:
        grouped[row["video_id"]].append(row)
    assert len(index)==8466 and all(row["row_index"]==i and row["video_id"] in allowed for i,row in enumerate(index))
    for window in windows:
        assert window["video_id"] in allowed
        grouped_windows[window["video_id"]].append(window)
    for event in read(paths["predictions"]):
        assert event["clip_id"] in allowed
        expected[event["clip_id"]].append(event)
    features_all=np.empty((len(index),26),dtype=np.float64)
    base_all=np.empty((len(index),3),dtype=np.float64)
    model=ResidualFusionModel().eval()
    identity=dict(feature_names=list(FEATURE_NAMES),mean=[0.]*26,std=[1.]*26)
    details, outputs = [], []
    for video in sorted(allowed):
        pool=grouped[video]
        rows=[r["row_index"] for r in pool]
        remap={row:i for i,row in enumerate(rows)}
        video_windows=[dict(w,center_row_index=remap[w["center_row_index"]],
            member_rows=[remap[i] for i in w["member_rows"]]) for w in grouped_windows[video]]
        wids=[w["window_index"] for w in video_windows]
        tick=time.perf_counter()
        features,base,diagnostics=build_features(pool,video_windows,old[rows],presence[wids],location[rows])
        with torch.inference_mode():
            residual=model(torch.from_numpy(transform(features,identity))).double()
            probabilities=torch.softmax(torch.from_numpy(base)+residual,-1).numpy()
        actual=select_events(pool,probabilities)
        elapsed=time.perf_counter()-tick
        exact=[event_key(e) for e in actual]==[event_key(e) for e in expected[video]]
        union_frames={e["frame_id"] for e in diagnostics["union_events"]}
        neutral=all(np.array_equal(base[i],np.zeros(3)) for i,c in enumerate(pool) if c["native_frame"] not in union_frames)
        features_all[rows]=features
        base_all[rows]=base
        details.append(dict(video_id=video,candidates=len(pool),windows=len(video_windows),outputs=len(actual),
            frame_pts_xy_exact=exact,non_union_base_zero=neutral,runtime_seconds=elapsed))
        outputs.append(dict(video_id=video,events=actual))
    checks=mechanism_checks()
    passed=(len(allowed)==121 and all(r["frame_pts_xy_exact"] and r["non_union_base_zero"] for r in details)
            and all(v for k,v in checks.items() if k!="parameter_count"))
    np.savez(output / "features.npz",features=features_all,base_logits=base_all)
    with (output / "predictions.jsonl").open("w",encoding="utf-8") as stream:
        for result in outputs:
            stream.write(json.dumps(result,allow_nan=False)+"\n")
    sources=[Path(__file__)]+list((EXP / "versions/v001/participant/pingpang/participant/event_disagreement_v001").glob("*.py"))
    report=dict(passed=passed,processed_videos=len(allowed),candidate_rows=len(index),window_rows=len(windows),
        output_count=sum(r["outputs"] for r in details),all_frame_pts_xy_exact=all(r["frame_pts_xy_exact"] for r in details),
        all_non_union_base_zero=all(r["non_union_base_zero"] for r in details),
        zero_candidate_videos=[r["video_id"] for r in details if not r["candidates"]],
        feature_names=list(FEATURE_NAMES),mechanism_checks=checks,videos=details,
        features_npz=dict(path=(output / "features.npz").relative_to(ROOT).as_posix(),sha256=sha(output / "features.npz"),
            alignment="Original index row_index",scope="Existing held-source OOF; outer held test only, never nested training features"),
        input_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in paths.values()},
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources},
        total_runtime_seconds=sum(r["runtime_seconds"] for r in details),
        scope="CPU evidence/MLP/selection replay, excludes detector, native feature extraction and expert inference; not full FPS",
        normalization="Identity only for zero network; no121 normalization fit",training_runs=0,scoring_runs=0,
        GT_read=False,public15_used=False,protected33_used=False)
    save(output / "report.json",report)
    return report


def main():
    output=EXP / "runs/zero_residual_v001"
    summary=EXP / "analysis/zero_residual_v001.json"
    if output.exists() or summary.exists():
        raise FileExistsError("Preserve existing run")
    output.mkdir(parents=True)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,exit_code=1)
    save(output / "run_status.json",status)
    tick=time.perf_counter()
    try:
        report=execute(output)
        save(summary,report)
        status.update(completed=True,exit_code=0 if report["passed"] else 1)
        compact={k:v for k,v in report.items() if k not in ("videos","source_sha256","input_sha256","feature_names")}
        message=json.dumps(compact,ensure_ascii=False)
        (output / "console.log").write_text(message+"\n",encoding="utf-8")
        print(message,flush=True)
    except BaseException:
        status["error"]=traceback.format_exc()
        (output / "console.log").write_text(status["error"],encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        save(output / "run_status.json",status)
        (output / "exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")
    return status["exit_code"]


if __name__=="__main__":
    raise SystemExit(main())
