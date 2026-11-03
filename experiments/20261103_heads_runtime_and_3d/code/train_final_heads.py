"""Plan by default; --execute runs exactly two final CPU fits in a persistent session."""
from __future__ import annotations
import argparse
import contextlib
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback
import numpy as np

from final_fit_common import (EXP, PROTOCOL, SEAL, DATASET, DATASET_SHA, OLD_PROTOCOL_SHA,
    WEIGHTS, load, save, sha, require, load_inputs, verify_sources, own_sources, fresh_run_path)


def worker(job_path):
    started = time.perf_counter()
    job = load(job_path)
    folder = job_path.parent
    require(folder.parent.name == "fits" and folder.parent.parent.parent == (EXP / "runs").resolve(), "Worker job outside authorized run")
    kind = job["kind"]
    require(kind in ("tcn", "mlp") and folder.name == kind, "Worker model identity differs")
    with (folder / "worker_started.lock").open("x", encoding="ascii") as lock:
        lock.write(str(os.getpid())+"\n")
    status = {"completed": False, "exit_code": 1, "pid": os.getpid(), "kind": kind,
              "started_utc": datetime.now(timezone.utc).isoformat(), "fit_attempts": 1}
    try:
        require(job["protocol_sha256"] == sha(PROTOCOL) and job["source_seal_sha256"] == sha(SEAL) and
                job["dataset_manifest_sha256"] == DATASET_SHA, "Final worker job/source mismatch")
        trainer, protocol, xs, y, _, populations = load_inputs()
        import torch
        require(str(torch.__version__) == "2.1.2+cpu" and np.__version__ == "1.26.4", "Use fixed local CPU environment")
        rows = populations[kind]
        np.savez_compressed(folder / "training_rows.npz", training_rows=rows)
        # Reuse the exact validated fit function; only the authorized training rows change.
        model, norm, diagnostic = trainer.fit_model(xs[kind][rows], y[rows], kind, protocol, folder / "epochs.jsonl")
        require(diagnostic["epochs"] == 80 and diagnostic["optimizer_steps"] == 80*math.ceil(len(rows)/128), "Final optimizer/epoch count differs")
        scores = trainer.predict_scores(model, norm, xs[kind][rows], kind)
        diagnostic.update(in_sample_training_accuracy=float((scores.argmax(1) == y[rows]).mean()),
            in_sample_training_ce=float(-np.log(np.maximum(scores[np.arange(len(rows)), y[rows]], np.finfo(np.float32).tiny)).mean()),
            metric_scope="In-sample fit diagnostics only; not OOF or generalization", final_fit=True,
            dataset_manifest_sha256=DATASET_SHA, final_fit_protocol_sha256=sha(PROTOCOL),
            source_training_protocol_sha256=OLD_PROTOCOL_SHA)
        save(folder / "fit_diagnostic.json", diagnostic)
        target = WEIGHTS / kind
        target.mkdir(exist_ok=False)
        save(target / "normalization.json", norm)
        checkpoint = {"kind": kind, "classes": list(model.classes), "input_dim": model.input_dim,
            "state_dict": model.state_dict(), "normalization": norm, "protocol_sha256": sha(PROTOCOL),
            "final_fit_protocol_sha256": sha(PROTOCOL), "source_training_protocol_sha256": OLD_PROTOCOL_SHA,
            "dataset_manifest_sha256": DATASET_SHA, "training_rows": len(rows),
            "training_rows_sha256": sha(folder / "training_rows.npz"), "epoch": 80, "seed": 20261103,
            "old_weights_loaded": False, "final_fit": True, "input_feature_scope": "fixed921 current121 candidates only"}
        torch.save(checkpoint, target / "model.pt")
        back = torch.load(target / "model.pt", map_location="cpu", weights_only=True)
        require(back["normalization"] == load(target / "normalization.json") and
                all(torch.equal(v, back["state_dict"][k]) for k, v in model.state_dict().items()), "Final checkpoint serialization mismatch")
        status.update(completed=True, exit_code=0, epochs=80, optimizer_steps=diagnostic["optimizer_steps"],
            training_rows=len(rows), class_counts=diagnostic["class_counts"],
            weights={"model": {"path": f"{kind}/model.pt", "sha256": sha(target / "model.pt"), "bytes": (target / "model.pt").stat().st_size},
                     "normalization": {"path": f"{kind}/normalization.json", "sha256": sha(target / "normalization.json"), "bytes": (target / "normalization.json").stat().st_size}},
            classes=list(model.classes), input_dim=model.input_dim,
            run_artifacts_sha256={n: sha(folder / n) for n in ("epochs.jsonl", "training_rows.npz", "fit_diagnostic.json")})
        verify_sources()
    except BaseException:
        status.update(completed=False, exit_code=1, traceback=traceback.format_exc())
        print(status["traceback"], flush=True)
    finally:
        status.update(worker_wall_seconds=time.perf_counter()-started, finished_utc=datetime.now(timezone.utc).isoformat())
        save(folder / "fit_status.json", status)
        (folder / "worker_exit_code.txt").write_text(str(status["exit_code"])+"\n")
    return status["exit_code"]


def supervise(output, plan):
    started = time.perf_counter()
    status = {"schema": "candidate_heads_final_fit_run.v1", "completed": False, "exit_code": 1,
              "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(), "fits": [],
              "model_fits_planned": 2, "model_fits_completed": 0, "optimizer_updates": 0,
              "protocol_sha256": plan["protocol_sha256"], "dataset_manifest_sha256": DATASET_SHA,
              "source_seal_sha256": plan["source_seal_sha256"], "event_scoring": False,
              "generalization_evaluation": False, "automatic_retries": 0}
    child = None
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Termination signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    (output / "supervisor.pid").write_text(str(os.getpid())+"\n")
    try:
        require(not WEIGHTS.exists(), "Preserve existing final weights/partial attempt")
        WEIGHTS.mkdir(parents=True, exist_ok=False)
        save(output / "run_status.json", status)
        for kind in ("tcn", "mlp"):
            remain = 300-(time.perf_counter()-started)
            require(remain > 0, "Whole final-fit budget exhausted")
            folder = output / "fits" / kind
            folder.mkdir(parents=True, exist_ok=False)
            job = {"kind": kind, "protocol_sha256": plan["protocol_sha256"],
                   "source_seal_sha256": plan["source_seal_sha256"], "dataset_manifest_sha256": DATASET_SHA}
            save(folder / "job.json", job)
            command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--execute", "--worker-job", str(folder / "job.json")]
            row = {"kind": kind, "status": "running", "command": command, "fit_directory": folder.relative_to(output).as_posix()}
            status["fits"].append(row)
            print("Starting final " + kind, flush=True)
            process_start = time.perf_counter()
            with (folder / "console.log").open("xb") as log:
                child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                row["pid"] = child.pid
                save(output / "run_status.json", status)
                try:
                    code = child.wait(timeout=min(120, remain))
                except subprocess.TimeoutExpired:
                    child.kill(); child.wait()
                    row.update(status="timeout", exit_code=child.returncode)
                    (folder / "actual_process_exit_code.txt").write_text(str(child.returncode)+"\n")
                    raise RuntimeError("Hard final-fit timeout; no retry, no shortened epoch count")
            row.update(exit_code=code, subprocess_wall_seconds=time.perf_counter()-process_start)
            (folder / "actual_process_exit_code.txt").write_text(str(code)+"\n")
            require(code == 0, "Final fit worker failed; preserve partial artifacts")
            fs = load(folder / "fit_status.json")
            require(fs["completed"] and fs["exit_code"] == 0 and fs["epochs"] == 80 and fs["optimizer_steps"] == 480, "Final fit receipt differs")
            require(fs["training_rows"] == (641 if kind == "tcn" else 758), "Final population differs")
            for artifact in fs["weights"].values():
                require(sha(WEIGHTS / artifact["path"]) == artifact["sha256"], "Final weight identity changed")
            for name, digest in fs["run_artifacts_sha256"].items():
                require(sha(folder / name) == digest, "Final fit log/indices identity changed")
            row.update(status="completed", fit_status_sha256=sha(folder / "fit_status.json"),
                       epochs=80, optimizer_steps=480, training_rows=fs["training_rows"],
                       classes=fs["classes"], input_dim=fs["input_dim"], weights=fs["weights"])
            status["model_fits_completed"] += 1
            status["optimizer_updates"] += 480
            save(output / "run_status.json", status)
            child = None
        verify_sources()
        require(time.perf_counter()-started <= 300, "Final execution exceeded total budget")
        manifest = {"schema": "heads_final_runtime_weights.v1", "completed": True, "model_fits": 2,
            "training_protocol_sha256": sha(PROTOCOL), "final_fit_protocol_sha256": sha(PROTOCOL),
            "source_training_protocol_sha256": OLD_PROTOCOL_SHA, "dataset_manifest_sha256": DATASET_SHA,
            "epoch": 80, "seed": 20261103, "old_weights_loaded": False,
            "models": {r["kind"]: {"classes": r["classes"], "input_dim": r["input_dim"],
                        "training_rows": r["training_rows"],
                        "model_path": r["weights"]["model"]["path"], "model_sha256": r["weights"]["model"]["sha256"],
                        "normalization_path": r["weights"]["normalization"]["path"],
                        "normalization_sha256": r["weights"]["normalization"]["sha256"]} for r in status["fits"]},
            "deployment_relative_root": "participant/weights/heads_final_v001",
            "training_run": output.relative_to(EXP).as_posix(), "in_sample_metrics_are_not_generalization": True}
        save(WEIGHTS / "manifest.json", manifest)
        report = {"schema": "candidate_heads_final_fit_report.v1", "model_fits": 2, "epochs_per_fit": 80,
            "optimizer_updates": 960, "protocol_sha256": sha(PROTOCOL), "source_training_protocol_sha256": OLD_PROTOCOL_SHA,
            "dataset_manifest_sha256": DATASET_SHA, "source_seal_sha256": sha(SEAL),
            "weights_manifest_sha256": sha(WEIGHTS / "manifest.json"), "weights_root": str(WEIGHTS),
            "fits": status["fits"], "generalization_evaluation": False, "public15_or_protected33_used": False,
            "event_scoring": False, "threshold_or_epoch_search": False,
            "limits": ["Fit-in-sample diagnostics are not OOF or generalization", "Final checkpoint alone does not authorize runtime/default adoption"]}
        save(output / "report.json", report)
        status.update(completed=True, exit_code=0, report_sha256=sha(output / "report.json"),
                      weights_manifest_sha256=report["weights_manifest_sha256"])
    except BaseException:
        status.update(completed=False, exit_code=1, traceback=traceback.format_exc())
        print(status["traceback"], flush=True)
    finally:
        if child is not None and child.poll() is None:
            child.kill(); child.wait()
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), supervisor_wall_seconds=time.perf_counter()-started)
        save(output / "run_status.json", status)
        (output / "supervisor_exit_code.txt").write_text(str(status["exit_code"])+"\n")
    return status["exit_code"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--worker-job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        require(args.execute and args.output is None, "Internal fit job requires explicit --execute")
        return worker(args.worker_job.resolve())
    require(args.output is not None, "A fresh runs/final* output is required")
    output = fresh_run_path(args.output)
    _, protocol, _, _, index, populations = load_inputs()
    if args.execute:
        require(not WEIGHTS.exists(), "Preserve existing final weights; no implicit repeat")
    output.mkdir(parents=True, exist_ok=False)
    plan = {"argv": sys.argv, "execute": args.execute, "model_fits_planned": 2,
        "training_rows": {k: len(v) for k, v in populations.items()}, "expected_optimizer_updates_each": 480,
        "authorized_input_videos": 121, "candidate_videos": len({r["video_id"] for r in index}),
        "training_video_counts": {k: len({index[i]["video_id"] for i in v}) for k, v in populations.items()},
        "protocol_sha256": sha(PROTOCOL), "source_seal_sha256": sha(SEAL), "dataset_manifest_sha256": DATASET_SHA,
        "input_dataset": str(DATASET), "weights_root": str(WEIGHTS), "inference_external_training_dependency": False,
        "launch_mode": "foreground persistent execution; no detach-and-exit wrapper",
        "hard_timeout_seconds_each_fit": 120, "whole_execution_timeout_seconds": 300}
    save(output / "plan.json", plan)
    if not args.execute:
        save(output / "run_status.json", {"completed": False, "plan_validated": True, "exit_code": 0,
            "model_fits": 0, "optimizer_updates": 0, "weights_created": False, "protocol_sha256": sha(PROTOCOL)})
        print(json.dumps({"plan_validated": True, "fits_started": 0, "output": str(output)}))
        return 0
    save(output / "launch_receipt.json", {"argv": sys.argv, "pid": os.getpid(), "code_sha256": sha(Path(__file__)),
         "started_utc": datetime.now(timezone.utc).isoformat(), "training_completed": False,
         "persistent_log": "supervisor.log", "foreground_session_required": True})
    with (output / "supervisor.log").open("x", encoding="utf-8", buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            code = supervise(output, plan)
    (output / "launcher_exit_code.txt").write_text(str(code)+"\n")
    print(json.dumps({"final_fit_exit_code": code, "output": str(output)}), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
