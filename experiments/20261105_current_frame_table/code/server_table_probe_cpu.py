"""One explicit CPU-decode follow-up, reusing the untouched uploaded GPU bundle."""
import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

PARENT_RUNNER_SHA="dbe4dd5c8726cc1654714344828d4d696b8137300a07753eb1daf72a779e82eb"
PAYLOAD_SHA="8d6d09d5af453eba38a8415eeaa4af7d6f9a05cd63fb7c5064e817d83b5e8e1c"
GPU_FAILURE_SHA="398e1983660029658b8cea65758c9e0058e62ba9b0cbaf65d7979d4a1b0a6abe"


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--gpu-failure-receipt",type=Path)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args()
    bundle,output=args.bundle_root.resolve(),args.output.resolve()
    sys.path.insert(0,str(bundle/"code"))
    base=importlib.import_module("server_table_probe")
    base.exact(bundle/"code/server_table_probe.py",PARENT_RUNNER_SHA)
    base.exact(bundle/"PAYLOAD_MANIFEST.json",PAYLOAD_SHA)
    failure=(args.gpu_failure_receipt or bundle.parent/"runs/probe10_v001/batch_receipt.json").resolve()
    base.exact(failure,GPU_FAILURE_SHA)
    previous=base.read(failure)
    if previous["completed"] or previous["model_runs_started"]!=1 or previous["exit_code"]!=1:
        raise ValueError("Expected original failed GPU-decode run, with table arm never started")
    output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    report=dict(completed=False,execute_requested=args.execute,pid=os.getpid(),model_runs_started=0,arms=[],
        started_at_utc=datetime.now(timezone.utc).isoformat(),decoder="cpu",detector_backend="tensorrt_cached",
        decoder_change=dict(original="gpu",current="cpu",both_arms_same=True,official_decoder_unmodified=True,
            reason="GPU decoder emitted extra frame IDs beyond native PyAV PTS on seven fixed development clips; explicit native CPU decode for this cost/coverage comparison",
            original_failure_path=str(failure),original_failure_sha256=GPU_FAILURE_SHA,
            source_sha256=base.sha(Path(__file__)),frozen_payload_sha256=PAYLOAD_SHA),
        training_runs=0,scoring_runs=0,GT_read=False,public15_used=False,protected33_used=False,
        limitation="CPU decoder changes the measured runtime path; no competition-GPU FPS or earlier GPU-pair claim")
    try:
        inventory,plan,index=base.verify_assets(bundle,allow_missing_external=False)
        runtime=bundle/"version/participant"
        commands={arm:[sys.executable,"-B","-c",base.PRELUDE,str(runtime/"pingpang/run.py"),
            "--input",str(bundle/"input"),"--output",str(output/arm),"--solution",entry,
            "--decoder","cpu","--timeout-sec",str(plan["per_arm_seconds"])] for arm,entry in base.ARMS.items()}
        base.save(output/"plan.json",dict(commands=commands,decoder="cpu",source_bundle_decoder="gpu",
            decoder_change=report["decoder_change"],engine=plan["engine"],expected=plan["expected"],
            unchanged_assets=True,no_automatic_retry=True,shared_thread_prelude=base.PRELUDE))
        if not args.execute:
            report.update(plan_validated=True,exit_code=0)
            return 0
        if sys.platform!="linux":
            raise RuntimeError("Execution requires original Linux GPU environment")
        signal.signal(signal.SIGTERM,lambda signum,frame:(_ for _ in ()).throw(KeyboardInterrupt("Batch terminated")))
        env=base.clean_environment();env["CUDA_VISIBLE_DEVICES"]="0"
        checks=[(["nvidia-smi","-L"],"gpu_inventory"),(["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"],"gpu_busy")]
        for task in ("pingpang","basketball"):
            checks.extend([([sys.executable,"-B",str(runtime/task/"integrity.py"),"--verify"],task+"_integrity"),
                ([sys.executable,"-B",str(runtime/task/"scripts/check_env.py")],task+"_environment")])
        for cmd,name in checks:
            result=base.command(cmd,output/"checks"/(name+".log"),120,env,cwd=runtime)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Official preflight failed: "+name)
            if name=="gpu_busy" and (output/"checks/gpu_busy.log").read_text(encoding="utf-8").strip():
                raise RuntimeError("Existing GPU workload; no inference launched")
        engine=Path(plan["engine"]["server_path"]);base.exact(engine,base.ENGINE_SHA)
        for arm in base.ARMS:
            folder=output/arm;target=folder/"trt_cache"/base.ENGINE_REL
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(engine,target);base.exact(target,base.ENGINE_SHA)
            report["model_runs_started"]+=1;base.save(output/"batch_receipt.json",report)
            result=base.command(commands[arm],folder/"console.log",plan["per_arm_seconds"],env,
                monitor_fallback=True,resource_path=folder/"resource_samples.jsonl",cwd=runtime)
            report["arms"].append(dict(arm=arm,decoder="cpu",**result))
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError(arm+" failed; preserve outputs and stop")
            status=base.read(folder/"run_status.json");base.validate_arm(status,index)
            result.update(decoder="cpu",timing=status["timing"],performance=status["performance"],
                predictions_sha256=base.sha(folder/"predictions.jsonl"),run_status_sha256=base.sha(folder/"run_status.json"),
                decision_validation=base.validate_decisions(folder,index,plan,arm))
            base.save(folder/"arm_receipt.json",dict(arm=arm,completed=True,**result))
            report["arms"][-1]=dict(arm=arm,completed=True,**result)
        keys=("video_id","frame_id","x","y")
        baseline=[{k:r[k] for k in keys} for r in base.lines(output/"DENSE_UNION/predictions.jsonl")]
        observed=[{k:r[k] for k in keys} for r in base.lines(output/"CURRENT_FRAME_TABLE/predictions.jsonl")]
        report["output_equivalence"]=dict(final_frame_xy_and_order_exact=baseline==observed,compared_fields=list(keys),
            baseline_rows=len(baseline),probe_rows=len(observed),event_scoring=False)
        if baseline!=observed:
            raise ValueError("Observation-only probe changed final events")
        base.verify_assets(bundle)
        report.update(completed=True,exit_code=0)
        return 0
    except BaseException as error:
        report.update(exit_code=1,error=f"{type(error).__name__}: {error}",traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(),batch_wall_seconds=time.perf_counter()-started)
        base.save(output/"batch_receipt.json",report);base.save(output/"run_status.json",report)
        (output/"exit_code.txt").write_text(str(report["exit_code"])+"\n",encoding="ascii")


if __name__=="__main__":
    raise SystemExit(main())
