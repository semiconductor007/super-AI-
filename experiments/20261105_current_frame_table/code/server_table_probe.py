"""Fixed ten-video output-preserving table probe through the official runner."""
import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

from public_heads_batch import (ENGINE_REL, ENGINE_SHA, sha, save, contained, exact,
    clean_environment, command)

IDS = ["00_001", "01_001", "05_001", "06_001", "10_001", "13_001", "17_001", "19_001", "21_001", "22_001"]
ARMS = {"DENSE_UNION": "participant.dense_context_v001.union_solution:Solution",
        "CURRENT_FRAME_TABLE": "participant.current_frame_table_v001.solution:Solution"}
TABLE_SHA = "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df"
PRELUDE = ("import sys,json,runpy; from pathlib import Path; import torch,cv2; "
    "torch.set_num_threads(2); torch.set_num_interop_threads(1); cv2.setNumThreads(1); "
    "out=Path(sys.argv[sys.argv.index('--output')+1]); "
    "(out/'runtime_threads.json').write_text(json.dumps(dict(torch_threads=torch.get_num_threads(),"
    "torch_interop_threads=torch.get_num_interop_threads(),opencv_threads=cv2.getNumThreads()))+'\\n'); "
    "sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name='__main__')")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s]


def verify_assets(bundle, *, allow_missing_external=False):
    inventory = read(bundle / "PAYLOAD_MANIFEST.json")
    rows = inventory["files"] + inventory["external_assets"]
    names = [r["path"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate payload member")
    external = {r["path"]:r for r in inventory["external_assets"]}
    for row in rows:
        target = contained(bundle, row["path"])
        if allow_missing_external and row["path"] in external and not target.exists():
            continue
        exact(target, row["sha256"])
        if target.stat().st_size != row["bytes"]:
            raise ValueError("Payload size differs")
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file()
              and "__pycache__" not in p.parts and p.name != "PAYLOAD_MANIFEST.json"}
    expected = set(names) - {name for name in external if allow_missing_external and not contained(bundle,name).exists()}
    if actual != expected:
        raise ValueError("Payload missing or extra files")
    plan, protocol = read(bundle / "data/full_runtime_plan.json"), read(bundle / "data/protocol.json")
    if (plan["arms"] != ARMS or plan["arm_order"] != list(ARMS) or plan["video_ids"] != IDS
            or plan["expected"] != dict(videos=10,frames=3080) or plan["decoder"] != "gpu"
            or plan["per_arm_seconds"] != 1200 or plan["launcher_seconds"] != 1200
            or protocol["fixed_videos"] != IDS or protocol["arms_in_order"] != list(ARMS)
            or protocol["public_table_sha256"] != TABLE_SHA or protocol["public_table_batch_size"] != 4
            or any(protocol["data_roles"][k] for k in ("public15_used","protected33_used","labels_in_runtime_packet"))
            or plan["training_runs"] != 0 or plan["scoring_runs"] != 0 or plan["GT_read"]):
        raise ValueError("Frozen ten-video probe scope differs")
    exact(bundle / "data/protocol.json", plan["protocol_sha256"])
    index, manifest = read(bundle / "data/native_index.json"), read(bundle / "input/manifest.json")
    allowed = set(read(bundle / "data/development_videos.json")["video_ids"])
    if (len(allowed)!=121 or not set(IDS)<=allowed or index["frame_count"]!=3080
            or [r["video_id"] for r in index["clips"]]!=IDS or [r["video_id"] for r in manifest["videos"]]!=IDS):
        raise ValueError("Fixed development ten identity differs")
    wanted = {"manifest.json"}
    for clip, entry in zip(index["clips"],manifest["videos"]):
        if any(clip[a]!=entry[b] for a,b in (("path","path"),("width","width"),("height","height"),("frame_count","n_frames"))):
            raise ValueError("Native index/manifest mismatch")
        pts = clip["pts_seconds"]
        if len(pts)!=clip["frame_count"] or any(not math.isfinite(t) for t in pts) or any(b<=a for a,b in zip(pts,pts[1:])):
            raise ValueError("Native PTS invalid")
        exact(contained(bundle / "input",clip["path"]),clip["media_sha256"])
        wanted.add(clip["path"])
    if sum(c["frame_count"] for c in index["clips"])!=3080 or {p.relative_to(bundle/"input").as_posix() for p in (bundle/"input").rglob("*") if p.is_file()}!=wanted:
        raise ValueError("Input contains missing/additional videos or labels")
    return inventory,plan,index


def materialize_assets(bundle, inventory):
    for row in inventory["external_assets"]:
        target=contained(bundle,row["path"])
        if target.exists():
            exact(target,row["sha256"])
            continue
        source=Path(row["server_source"])
        exact(source,row["sha256"])
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        exact(target,row["sha256"])


def validate_arm(status,index):
    if status["status"]!="ok" or [r["video_id"] for r in status["videos"]]!=IDS:
        raise ValueError("Arm did not complete fixed ten in manifest order")
    for row,clip in zip(status["videos"],index["clips"]):
        if row["status"]!="ok" or row["frames"]!=clip["frame_count"] or row.get("cpu_fallback",False):
            raise ValueError("Frame coverage or CPU fallback differs")
    if any(status["totals"][k]!=v for k,v in dict(videos=10,ok=10,failed=0,skipped=0,cpu_fallback=0,frames=3080).items()):
        raise ValueError("Arm totals incomplete")
    if (status["solution_info"]["backend"]!="tensorrt_cached" or status["timing"]["engine_build_sec"]!=0
            or status["validation"]["n_errors"]!=0 or status["performance"]["total_frames"]!=3080):
        raise ValueError("Official cached backend/build/schema gate failed")


def validate_decisions(folder,index,plan,arm):
    predicted=lines(folder/"predictions.jsonl")
    key="dense_context_union" if arm=="DENSE_UNION" else "current_frame_table"
    directory=folder/key
    if {p.name for p in directory.glob("*.json")}!={vid+".json" for vid in IDS}:
        raise ValueError("Per-video receipt inventory incomplete")
    totals=dict(table_model_calls=0,requested_table_frames=0,table_usable_frames=0,table_unavailable_frames=0)
    for clip in index["clips"]:
        row=read(directory/(clip["video_id"]+".json"))
        if (row["video_id"]!=clip["video_id"] or row["decision_mode"]!=key
                or row["frame_count"]!=clip["frame_count"] or row["raw_observations"]!=clip["frame_count"]
                or row["selected_events"]!=sum(p["video_id"]==clip["video_id"] for p in predicted)
                or row["native_clock"]["fps_estimation_used"] is not False
                or row["native_clock"]["native_pts_count"]!=clip["frame_count"]
                or row["lifting_model_calls"]!=0 or row["spatial_redecode"]
                or row["build_inputs_calls"]!=1 or row["windows"]!=row["full_candidates"]
                or row["old_windows"]!=row["old_window_candidates"]):
            raise ValueError("Decision lifecycle/native clock/output mismatch")
        if arm=="DENSE_UNION":
            if row["table_model_calls"]!=0:
                raise ValueError("Control unexpectedly called table model")
        else:
            requested=row["requested_table_frames"]
            count=len(requested)
            if (requested!=sorted(set(requested)) or row["requested_table_frame_count"]!=count
                    or row["table_frames_attempted"]!=count or row["table_frames_completed"]!=count
                    or row["table_model_calls"]!=math.ceil(count/4)
                    or row["table_model_completed_calls"]!=row["table_model_calls"]
                    or row["table_usable_frames"]+row["table_unavailable_frames"]!=count
                    or row["registration_calls"]!=0 or row["events_unchanged"] is not True):
                raise ValueError("Target/table call/output-preservation accounting differs")
            if any(type(fid) is not int or not 0<=fid<clip["frame_count"]-1 for fid in requested):
                raise ValueError("Table target invented padding/final observation")
            evidence=row["table_evidence"]
            if [e["frame_id"] for e in evidence]!=requested:
                raise ValueError("Table evidence mapping differs from requested frames")
            for e in evidence:
                if (e["native_frame"]!=e["frame_id"] or e["width"]!=clip["width"] or e["height"]!=clip["height"]
                        or abs(e["pts_seconds"]-clip["pts_seconds"][e["frame_id"]])>1e-9
                        or e["native_pts_seconds"]!=e["pts_seconds"]):
                    raise ValueError("Table evidence native PTS differs")
                points,peaks,visible=e["keypoints_xy"],e["raw_peak"],e["visibility"]
                if (len(points)!=13 or any(len(p)!=2 for p in points) or len(peaks)!=13 or len(visible)!=13
                        or any(not math.isfinite(v) for p in points for v in p)
                        or any(not math.isfinite(v) for v in peaks+e["ball_xy"])
                        or len(e["ball_xy"])!=2 or e["status"] not in ("available","unavailable")
                        or not isinstance(e["quality"],dict) or "reason" not in e["quality"]
                        or (e["status"]=="available" and not e["quality"]["usable"])):
                    raise ValueError("Detailed table evidence is incomplete or nonfinite")
            merged=row["parent_merged_events"]
            parent_events=[p for p in predicted if p["video_id"]==clip["video_id"]]
            if ([{k:p[k] for k in ("frame_id","x","y")} for p in parent_events]
                    !=[{k:p[k] for k in ("frame_id","x","y")} for p in merged]):
                raise ValueError("Probe final event receipt differs from official predictions")
            totals["table_model_calls"]+=row["table_model_calls"]
            totals["requested_table_frames"]+=count
            totals["table_usable_frames"]+=row["table_usable_frames"]
            totals["table_unavailable_frames"]+=row["table_unavailable_frames"]
    info=read(folder/"run_status.json")["solution_info"][key]
    if (info["decision_mode"]!=key or info["head_assets"]!=plan["head_assets"]
            or info["lifting_model_loaded"] or info["spatial_redecode"]):
        raise ValueError("Wrong executed mode or 2D assets")
    if arm=="DENSE_UNION" and info["table_model_loaded"]:
        raise ValueError("Control loaded table model")
    if arm=="CURRENT_FRAME_TABLE" and (not info["table_model_loaded"] or info["table_asset"]!=TABLE_SHA or info["batch_size"]!=4):
        raise ValueError("Probe table asset differs")
    threads=read(folder/"runtime_threads.json")
    if threads!=dict(torch_threads=2,torch_interop_threads=1,opencv_threads=1):
        raise ValueError("Shared process thread setup differs")
    return dict(complete=True,videos=10,predictions=len(predicted),receipt_directory=key,
        receipt_sha256={p.name:sha(p) for p in directory.glob("*.json")},**totals)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    bundle,output=args.bundle_root.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=False)
    begin=time.perf_counter()
    report=dict(completed=False,execute_requested=args.execute,model_runs_started=0,pid=os.getpid(),
        started_at_utc=datetime.now(timezone.utc).isoformat(),arms=[],GT_read=False,public15_used=False,
        protected33_used=False,training_runs=0,scoring_runs=0)
    try:
        inventory,plan,index=verify_assets(bundle,allow_missing_external=True)
        runtime=bundle/"version/participant"
        commands={arm:[sys.executable,"-B","-c",PRELUDE,str(runtime/"pingpang/run.py"),
            "--input",str(bundle/"input"),"--output",str(output/arm),"--solution",entry,
            "--decoder","gpu","--timeout-sec",str(plan["per_arm_seconds"])] for arm,entry in ARMS.items()}
        save(output/"plan.json",dict(commands=commands,engine=plan["engine"],external_assets=inventory["external_assets"],
            expected=plan["expected"],timing=plan["timing"],no_automatic_retry=True,shared_thread_prelude=PRELUDE))
        if not args.execute:
            report.update(plan_validated=True,exit_code=0)
            return 0
        if sys.platform!="linux":
            raise RuntimeError("Real execution requires original Linux GPU environment")
        signal.signal(signal.SIGTERM,lambda signum,frame:(_ for _ in ()).throw(KeyboardInterrupt("Batch terminated")))
        materialize_assets(bundle,inventory)
        verify_assets(bundle)
        env=clean_environment();env["CUDA_VISIBLE_DEVICES"]="0"
        checks=[(["nvidia-smi","-L"],"gpu_inventory"),(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"],"gpu_busy")]
        for task in ("pingpang","basketball"):
            checks.extend([([sys.executable,"-B",str(runtime/task/"integrity.py"),"--verify"],task+"_integrity"),
                ([sys.executable,"-B",str(runtime/task/"scripts/check_env.py")],task+"_environment")])
        for cmd,name in checks:
            result=command(cmd,output/"checks"/(name+".log"),120,env,cwd=runtime)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Official preflight failed: "+name)
            if name=="gpu_busy" and (output/"checks/gpu_busy.log").read_text(encoding="utf-8").strip():
                raise RuntimeError("Existing GPU workload; no inference launched")
        engine=Path(plan["engine"]["server_path"]);exact(engine,ENGINE_SHA)
        for arm in ARMS:
            folder=output/arm;target=folder/"trt_cache"/ENGINE_REL
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(engine,target);exact(target,ENGINE_SHA)
            report["model_runs_started"]+=1;save(output/"batch_receipt.json",report)
            result=command(commands[arm],folder/"console.log",plan["per_arm_seconds"],env,
                monitor_fallback=True,resource_path=folder/"resource_samples.jsonl",cwd=runtime)
            report["arms"].append(dict(arm=arm,**result))
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError(arm+" failed; preserve outputs and stop")
            status=read(folder/"run_status.json");validate_arm(status,index)
            result.update(timing=status["timing"],performance=status["performance"],
                predictions_sha256=sha(folder/"predictions.jsonl"),run_status_sha256=sha(folder/"run_status.json"),
                decision_validation=validate_decisions(folder,index,plan,arm))
            save(folder/"arm_receipt.json",dict(arm=arm,completed=True,**result))
            report["arms"][-1]=dict(arm=arm,completed=True,**result)
        keys=("video_id","frame_id","x","y")
        baseline=[{k:r[k] for k in keys} for r in lines(output/"DENSE_UNION/predictions.jsonl")]
        observed=[{k:r[k] for k in keys} for r in lines(output/"CURRENT_FRAME_TABLE/predictions.jsonl")]
        report["output_equivalence"]=dict(final_frame_xy_and_order_exact=baseline==observed,compared_fields=list(keys),
            baseline_rows=len(baseline),probe_rows=len(observed),event_scoring=False)
        if baseline!=observed:
            raise ValueError("Observation-only probe changed official predictions")
        verify_assets(bundle)
        report.update(completed=True,exit_code=0)
        return 0
    except BaseException as error:
        report.update(exit_code=1,error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),batch_wall_seconds=time.perf_counter()-begin)
        save(output/"batch_receipt.json",report);save(output/"run_status.json",report)
        (output/"exit_code.txt").write_text(str(report["exit_code"])+"\n",encoding="ascii")


if __name__=="__main__":
    raise SystemExit(main())
