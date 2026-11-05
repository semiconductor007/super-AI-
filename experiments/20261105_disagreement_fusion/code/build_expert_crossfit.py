"""Generate one fixed batch of twelve source sets times two independent experts.

Original expert fit functions, losses and hyperparameters are reused unchanged.
This stage generates complement-source scores only; it never scores events.
"""
from __future__ import annotations
import argparse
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
OLD = ROOT / "experiments/20261104_event_decision_rebuild"
WINDOW = ROOT / "experiments/20261104_event_presence_location"
DATASET = WINDOW / "runs/dataset_v001"
OLD_DATASET = OLD / "runs/dataset_v002"
PROTOCOL = EXP / "expert_crossfit_protocol_v001.json"
OUTPUT = EXP / "runs/expert_crossfit_v001"
PLAN = EXP / "analysis/expert_crossfit_plan_v001.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def row_sha(rows):
    return hashlib.sha256(json.dumps(rows,separators=(",",":")).encode("ascii")).hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    obj=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def load_inputs():
    window=load_module("crossfit_original_window_trainer",WINDOW/"code/train_window_events.py")
    manifest,sources,index,windows,joint,folds=window.load_dataset(DATASET)
    old_manifest=read(OLD_DATASET/"manifest.json")
    assert sha(OLD_DATASET/"supervision.json")==old_manifest["output_sha256"]["supervision.json"]
    old_supervision=read(OLD_DATASET/"supervision.json")
    assert len(old_supervision["bags"])==1076 and len(joint["events"])==886
    cfg_old,cfg_window=read(OLD/"protocol.json"),window.configuration()
    for cfg in (cfg_old,cfg_window):
        assert cfg["training"]["epochs"]==80 and cfg["training"]["seed"]==20261103
        assert cfg["training"]["event_batch_size"]==64
    return window,manifest,sources,index,windows,old_supervision,joint,folds,cfg_old,cfg_window


def prepare():
    if PLAN.exists() or OUTPUT.exists():
        raise ValueError("Plan/run already exists; preserve frozen evidence")
    protocol=read(PROTOCOL)
    assert protocol["planned_expert_fits"]==24
    assert protocol["group_A_fold_ids"]==[0,2,4,6,8] and protocol["group_B_fold_ids"]==[1,3,5,7,9]
    window,manifest,sources,index,windows,local,joint,folds,cfg_old,cfg_window=load_inputs()
    groups={f["fold_id"]:dict(family=f["held_out_family"],videos=f["held_out_video_ids"]) for f in folds}
    allowed=set(read(window.ALLOWED)["video_ids"])
    assert len(allowed)==121 and set().union(*(set(g["videos"]) for g in groups.values()))==allowed
    family_to_fold={g["family"]:i for i,g in groups.items()}
    row_source=[family_to_fold[r["camera_family"]] for r in index]
    video_source={v:i for i,g in groups.items() for v in g["videos"]}
    A,B=protocol["group_A_fold_ids"],protocol["group_B_fold_ids"]
    subsets={"A":A,"B":B}
    subsets.update({f"A_without_{h:02d}":[i for i in A if i!=h] for h in A})
    subsets.update({f"B_without_{h:02d}":[i for i in B if i!=h] for h in B})
    plans=[]
    OUTPUT.mkdir(parents=True)
    for name,train_sources in subsets.items():
        held_sources=sorted(set(groups)-set(train_sources))
        train_videos=sorted(v for v,g in video_source.items() if g in train_sources)
        held_videos=sorted(allowed-set(train_videos))
        train_rows=[i for i,g in enumerate(row_source) if g in train_sources]
        held_rows=[i for i,g in enumerate(row_source) if g not in train_sources]
        common=dict(fold_id=name,held_out_family="complement_of_"+name,
            train_video_ids=train_videos,held_out_video_ids=held_videos,
            train_rows=train_rows,held_out_rows=held_rows)
        old_fold=dict(common,
            train_bag_indices=[i for i,b in enumerate(local["bags"]) if video_source[b["video_id"]] in train_sources],
            train_background_indices=[i for i in local["background_indices"] if row_source[i] in train_sources])
        old_legal=sorted({i for bi in old_fold["train_bag_indices"] for i in local["bags"][bi]["indices"]}|set(old_fold["train_background_indices"]))
        window_fold=dict(common,
            train_event_indices=[i for i,e in enumerate(joint["events"]) if video_source[e["video_id"]] in train_sources],
            train_background_windows=[i for i in joint["background_windows"] if video_source[windows[i]["video_id"]] in train_sources],
            held_out_window_indices=[i for i,w in enumerate(windows) if video_source[w["video_id"]] not in train_sources])
        window_member=window.fold_membership(windows,joint,window_fold)
        assert set(old_legal)<=set(train_rows) and not set(old_legal)&set(held_rows)
        assert set(train_rows).isdisjoint(held_rows) and len(train_rows)+len(held_rows)==8466
        assert all(row_source[i] in train_sources for i in old_legal+window_member["normalization_rows"])
        set_plan=dict(set_id=name,training_source_fold_ids=train_sources,prediction_source_fold_ids=held_sources,
            train_video_ids=train_videos,prediction_video_ids=held_videos,
            old_fold=old_fold,window_fold=window_fold,old_normalization_rows=old_legal,
            window_normalization_rows=window_member["normalization_rows"])
        path=OUTPUT/"plans"/(name+".json")
        save(path,set_plan)
        plans.append(dict(set_id=name,training_source_fold_ids=train_sources,prediction_source_fold_ids=held_sources,
            train_video_ids=train_videos,prediction_video_ids=held_videos,
            membership_path=relative(path),membership_sha256=sha(path),
            old=dict(training_events=len(old_fold["train_bag_indices"]),background_rows=len(old_fold["train_background_indices"]),
                normalization_rows=len(old_legal),normalization_membership_sha256=row_sha(old_legal)),
            window=dict(training_events=len(window_fold["train_event_indices"]),
                positive_windows=len(window_member["training_positive_window_indices"]),background_windows=len(window_fold["train_background_windows"]),
                normalization_rows=len(window_member["normalization_rows"]),
                normalization_membership_sha256=window_member["normalization_membership_sha256"]),
            prediction_rows=len(held_rows),prediction_windows=len(window_fold["held_out_window_indices"])))
    assemblies=[]
    for h in sorted(groups):
        side,other=(A,B) if h in A else (B,A)
        label,other_label=("A","B") if h in A else ("B","A")
        parts=[dict(expert_set=f"{label}_without_{h:02d}",score_source_fold_ids=other),
            dict(expert_set=other_label,score_source_fold_ids=[i for i in side if i!=h])]
        used=[]
        for part in parts:
            assert h not in subsets[part["expert_set"]] and h not in part["score_source_fold_ids"]
            assert set(subsets[part["expert_set"]]).isdisjoint(part["score_source_fold_ids"])
            used.extend(part["score_source_fold_ids"])
        assert sorted(used)==sorted(set(groups)-{h}) and len(used)==len(set(used))
        assemblies.append(dict(outer_held_out_fold_id=h,arbiter_training_parts=parts,
            outer_test_experts="Existing original old/window fold models trained on the other9sources",
            excludes_outer_source_from_every_feature_expert=True))
    paths=[Path(__file__),PROTOCOL,OLD/"protocol.json",WINDOW/"protocol.json",
        OLD/"code/train_event_decisions.py",WINDOW/"code/train_window_events.py",window.ALLOWED,
        OLD_DATASET/"manifest.json",OLD_DATASET/"supervision.json",DATASET/"manifest.json",
        *sorted((OLD/"versions/v001/participant/pingpang/participant/event_decision_v001").glob("*.py")),
        *sorted((WINDOW/"versions/v001/participant/pingpang/participant/event_window_v001").glob("*.py"))]
    plan=dict(schema="expert_crossfit_plan.v1",prepared_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(PROTOCOL),
        sets=plans,outer_assemblies=assemblies,source_groups=groups,
        sources_sha256={relative(p):sha(p) for p in paths},
        candidate_sources={k:dict(path=relative(p),sha256=sha(p)) for k,p in sources.items()},
        configurations=dict(old=cfg_old,window=cfg_window),training_fits=24,executed_fits=0,
        scoring_runs=0,public15_used=False,protected33_used=False,network_calls=0,
        deployment_crossfit=dict(parts=[dict(expert_set="A",score_source_fold_ids=B),dict(expert_set="B",score_source_fold_ids=A)]),
        score_scope="Every expert scores only complement sources; per-outer training slices must follow outer_assemblies")
    save(PLAN,plan)
    save(OUTPUT/"plan.json",plan)
    save(OUTPUT/"run_status.json",dict(phase="prepared",completed=False,exit_code=None,fits_completed=0))
    print(json.dumps(dict(prepared=True,sets=12,planned_expert_fits=24,outer_assemblies_verified=10,plan_sha256=sha(PLAN))),flush=True)


def execute():
    plan=read(PLAN)
    assert sha(PLAN)==sha(OUTPUT/"plan.json")
    for name,digest in plan["sources_sha256"].items():
        assert sha(ROOT/name)==digest,"Frozen source changed: "+name
    for entry in plan["sets"]:
        assert sha(ROOT/entry["membership_path"])==entry["membership_sha256"]
    old_status=read(OUTPUT/"run_status.json")
    if old_status.get("completed"):
        raise ValueError("This batch is already complete")
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,
        phase="running",completed=False,exit_code=None,fits_completed=0,new_fits_completed=0,reused_fits=0)
    save(OUTPUT/"run_status.json",status)
    (OUTPUT/"pid.txt").write_text(str(os.getpid())+"\n",encoding="ascii")
    tick=time.perf_counter()
    try:
        import numpy as np
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        window,manifest,sources,index,windows,local,joint,folds,cfg_old,cfg_window=load_inputs()
        old=load_module("crossfit_original_old_trainer",OLD/"code/train_event_decisions.py")
        sys.path.insert(0,str(window.RUNTIME))
        with np.load(sources["features"],allow_pickle=False) as archive:
            sequence,summary=archive["sequence"],archive["summary"]
        assert sequence.shape==(8466,15,23) and summary.shape==(8466,44)
        save(OUTPUT/"source_seal.json",dict(plan_sha256=sha(PLAN),sources_sha256=plan["sources_sha256"],
            candidate_sources=plan["candidate_sources"],torch_version=torch.__version__,python=sys.version))
        receipts=[]
        for entry in plan["sets"]:
            member=read(ROOT/entry["membership_path"])
            for name in ("old","window"):
                out=OUTPUT/"sets"/entry["set_id"]/name
                complete=out/"crossfit_receipt.json"
                if complete.exists():
                    receipt=read(complete)
                    assert receipt["membership_sha256"]==entry["membership_sha256"]
                    for filename,digest in receipt["output_sha256"].items():
                        assert sha(out/filename)==digest
                    status["reused_fits"]+=1
                    print(f"{entry['set_id']}/{name} reuse completed frozen fit",flush=True)
                else:
                    if out.exists():
                        raise ValueError(f"Preserve unfinished fit {out}; use targeted continuation, never retrain completed fits")
                    fold=member[name+"_fold"]
                    started=datetime.now(timezone.utc).isoformat()
                    if name=="old":
                        held,probabilities,result=old.fit_fold(sequence,summary,local,fold,cfg_old,out)
                        np.save(out/"probabilities.npy",probabilities)
                        assert np.isfinite(probabilities).all() and probabilities.shape==(len(held),3)
                        np.save(out/"held_rows.npy",held)
                    else:
                        held,held_windows,locations,presence,result=window.fit_fold(sequence,summary,windows,joint,fold,cfg_window,out,old)
                        np.save(out/"held_rows.npy",held)
                        np.save(out/"held_window_indices.npy",held_windows)
                        assert np.isfinite(locations).all() and np.isfinite(presence).all()
                        assert locations.shape==(len(held),2) and presence.shape==(len(held_windows),3)
                    assert np.array_equal(held,np.asarray(fold["held_out_rows"],dtype=np.int64))
                    if name=="window":
                        assert np.array_equal(held_windows,np.asarray(fold["held_out_window_indices"],dtype=np.int64))
                    receipt=dict(set_id=entry["set_id"],expert=name,training_source_fold_ids=entry["training_source_fold_ids"],
                        prediction_source_fold_ids=entry["prediction_source_fold_ids"],started_utc=started,
                        finished_utc=datetime.now(timezone.utc).isoformat(),membership_sha256=entry["membership_sha256"],
                        asset_path=relative(out),fit=result,epochs=80,seed=20261103,scoring_runs=0,
                        output_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file()},completed=True)
                    save(complete,receipt)
                    status["new_fits_completed"]+=1
                    print(f"{entry['set_id']}/{name} complete: {result['fit_seconds']:.1f}s",flush=True)
                receipts.append(receipt)
                status["fits_completed"]+=1
                status["last_completed_fit"]=entry["set_id"]+"/"+name
                save(OUTPUT/"run_status.json",status)
        assert len(receipts)==24
        result=dict(completed=True,plan_sha256=sha(PLAN),protocol_sha256=sha(PROTOCOL),fits=receipts,
            completed_fits=24,new_fits_completed=status["new_fits_completed"],reused_fits=status["reused_fits"],
            training_seconds=sum(r["fit"]["fit_seconds"] for r in receipts),
            score_scope=plan["score_scope"],outer_assemblies=plan["outer_assemblies"],
            source_seal_sha256=sha(OUTPUT/"source_seal.json"),scoring_runs=0,public15_used=False,protected33_used=False,
            full_video_inference_fps=None,network_calls=0)
        save(OUTPUT/"report.json",result)
        save(EXP/"analysis/expert_crossfit_receipt_v001.json",result)
        status.update(completed=True,phase="completed",exit_code=0)
        print(json.dumps(dict(completed=True,fits=24,training_seconds=result["training_seconds"],scoring_runs=0)),flush=True)
    except BaseException:
        status.update(exit_code=1,error=traceback.format_exc())
        traceback.print_exc()
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        save(OUTPUT/"run_status.json",status)
        (OUTPUT/"exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare-plan",action="store_true")
    mode.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    prepare() if args.prepare_plan else execute()
