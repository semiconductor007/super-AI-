"""Fixed twenty CPU fits; default plan-only. --execute starts a durable supervisor."""
from __future__ import annotations
import argparse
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

from build_head_dataset import EXP, PROTOCOL, PROTOCOL_SHA, load, lines, save, jsonl, sha, require, verify_dataset, validate_folds
from participant.candidate_heads_2d_v001.normalization import fit_statistics, transform
from participant.candidate_heads_2d_v001.inference import center_logits, predict_scores, deletion_flags


def inputs(dataset):
    verify_dataset(dataset)
    index = lines(dataset / "metadata/index.jsonl")
    folds = load(dataset / "splits/folds.json")
    validate_folds(folds["folds"], folds["video_groups"])
    with np.load(dataset / "runtime/features.npz", allow_pickle=False) as f:
        xs = {"tcn": f["sequence_2d"].copy(), "mlp": f["summary_2d"].copy()}
    with np.load(dataset / "training/targets.npz", allow_pickle=False) as f:
        require(set(f.files) == {"y", "tcn_eligible", "mlp_eligible"}, "Training sidecar shape differs")
        y = f["y"].copy()
        require(np.array_equal(f["tcn_eligible"], (y >= 0) & (y < 2)) and np.array_equal(f["mlp_eligible"], y >= 0), "Target eligibility changed")
    require(len(index) == len(y) == 921 and len({r["candidate_id"] for r in index}) == 921, "921 identity gate failed")
    for i, row in enumerate(index):
        require(row["row_index"] == i and row["camera_family"] == folds["video_groups"][row["video_id"]], "Metadata row/family differs")
    for fold in folds["folds"]:
        expected_hold = [i for i, r in enumerate(index) if r["camera_family"] == fold["held_out_family"]]
        require(fold["held_out_rows"] == expected_hold, "Heldout row membership differs")
        for kind, n in (("tcn", 2), ("mlp", 3)):
            expected_train = [i for i, r in enumerate(index) if r["camera_family"] != fold["held_out_family"] and 0 <= y[i] < n]
            require(fold["train_rows"][kind] == expected_train and not set(expected_train) & set(expected_hold), "Train/heldout leakage")
    return xs, y, index, folds["folds"]


def fit_model(training_x, training_y, kind, protocol, epoch_log):
    """Only receives the supervised training subset. No validation argument/access."""
    import torch
    from participant.candidate_heads_2d_v001.models import TemporalContactHead, ThreeClassMLP
    require(str(torch.__version__) == protocol["training"]["torch_version"], "Fixed CPU torch environment differs")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    seed = protocol["training"]["seed"]
    torch.manual_seed(seed)
    rng = torch.Generator(device="cpu").manual_seed(seed)
    require(kind in ("tcn", "mlp") and set(np.unique(training_y)) == set(range(2 if kind == "tcn" else 3)), "Required training classes missing")
    statistics = fit_statistics(training_x, kind)
    x = torch.from_numpy(transform(training_x, statistics, kind))
    y = torch.from_numpy(np.asarray(training_y, dtype=np.int64))
    model = TemporalContactHead(23) if kind == "tcn" else ThreeClassMLP(27)
    model.cpu().float().train()
    cfg = protocol["optimizer"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], betas=tuple(cfg["betas"]),
                                 eps=cfg["epsilon"], weight_decay=cfg["weight_decay"])
    started, steps, final_gradient_norm = time.perf_counter(), 0, None
    with epoch_log.open("x", encoding="utf-8") as stream:
        for epoch in range(1, protocol["training"]["epochs"]+1):
            order = torch.randperm(len(y), generator=rng)
            weighted_loss = 0.
            for start in range(0, len(y), protocol["training"]["batch_size"]):
                require(time.perf_counter()-started < protocol["training"]["maximum_seconds_per_fit"], "Fit time budget exceeded")
                idx = order[start:start+protocol["training"]["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                logits = center_logits(model, x[idx], kind)
                loss = torch.nn.functional.cross_entropy(logits, y[idx])
                require(bool(torch.isfinite(loss)), "Nonfinite loss")
                loss.backward()
                squared = 0.
                for parameter in model.parameters():
                    require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()), "Nonfinite or absent training gradient")
                    squared += float(parameter.grad.square().sum())
                final_gradient_norm = math.sqrt(squared)
                optimizer.step()
                require(all(bool(torch.isfinite(p).all()) for p in model.parameters()), "Nonfinite trained parameter")
                weighted_loss += float(loss.detach()) * len(idx)
                steps += 1
            stream.write(json.dumps({"epoch": epoch, "training_online_ce": weighted_loss/len(y),
                                    "optimizer_steps": steps, "elapsed_fit_seconds": time.perf_counter()-started})+"\n")
            stream.flush()
    return model, statistics, {"epochs": epoch, "optimizer_steps": steps,
        "training_rows": len(y), "class_counts": np.bincount(training_y, minlength=2 if kind == "tcn" else 3).tolist(),
        "pure_fit_wall_seconds": time.perf_counter()-started, "final_minibatch_gradient_norm": final_gradient_norm,
        "checkpoint_selection": "fixed_epoch80", "validation_access_during_fit": False,
        "seed_reset": seed, "torch_threads": torch.get_num_threads(), "torch_interop_threads": torch.get_num_interop_threads()}


def fit_worker(job_path):
    import torch
    job = load(job_path)
    out, dataset = job_path.parent, Path(job["dataset"])
    status = {"completed": False, "exit_code": 1, "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat()}
    started = time.perf_counter()
    try:
        require(sha(dataset / "manifest.json") == job["dataset_manifest_sha256"] and sha(PROTOCOL) == job["protocol_sha256"], "Fit job/source changed")
        xs, y, _, folds = inputs(dataset)
        fold, kind = folds[job["fold_id"]], job["kind"]
        require(kind in ("tcn", "mlp") and fold["held_out_family"] == job["held_out_family"], "Invalid fold job")
        tr, ho = np.asarray(fold["train_rows"][kind], dtype=np.int64), np.asarray(fold["held_out_rows"], dtype=np.int64)
        np.savez_compressed(out / "row_indices.npz", train_rows=tr, held_out_rows=ho)
        model, norm, diagnostic = fit_model(xs[kind][tr], y[tr], kind, load(PROTOCOL), out / "epochs.jsonl")
        # Holdout features first reach the model only after the fixed final epoch.
        scores = predict_scores(model, norm, xs[kind][ho], kind)
        train_scores = predict_scores(model, norm, xs[kind][tr], kind)
        save(out / "normalization.json", norm)
        torch.save({"kind": kind, "classes": list(model.classes), "input_dim": model.input_dim,
                    "state_dict": model.state_dict(), "normalization": norm, "protocol_sha256": PROTOCOL_SHA,
                    "epoch": 80, "seed": 20261103, "old_weights_loaded": False}, out / "model.pt")
        np.savez_compressed(out / "heldout_scores.npz", row_indices=ho, probabilities=scores)
        pred = train_scores.argmax(1)
        diagnostic["final_training_accuracy"] = float((pred == y[tr]).mean())
        diagnostic["final_training_ce"] = float(-np.log(np.maximum(train_scores[np.arange(len(tr)), y[tr]], np.finfo(np.float32).tiny)).mean())
        save(out / "fit_diagnostic.json", diagnostic)
        require(sha(dataset / "manifest.json") == job["dataset_manifest_sha256"], "Dataset manifest changed during fit")
        status.update(completed=True, exit_code=0, epochs=80,
                      output_sha256={n: sha(out / n) for n in ("model.pt", "normalization.json", "heldout_scores.npz", "row_indices.npz", "fit_diagnostic.json", "epochs.jsonl")})
    except BaseException:
        status["traceback"] = traceback.format_exc()
        print(status["traceback"], flush=True)
    finally:
        status.update(process_wall_seconds=time.perf_counter()-started, finished_utc=datetime.now(timezone.utc).isoformat())
        save(out / "fit_status.json", status)
        (out / "worker_exit_code.txt").write_text(str(status["exit_code"])+"\n")
    return status["exit_code"]


def classification(y, scores, groups, classes):
    answer = {}
    for group in ["overall"]+sorted(set(groups)):
        selected = (y >= 0) & (y < classes)
        if group != "overall":
            selected &= np.asarray([g == group for g in groups])
        matrix = np.zeros((classes, classes), dtype=np.int64)
        for truth, pred in zip(y[selected], scores[selected].argmax(1)):
            matrix[truth, pred] += 1
        support = matrix.sum(1)
        answer[group] = {"confusion_true_rows_predicted_columns": matrix.tolist(), "support": support.tolist(),
                         "accuracy": float(np.trace(matrix)/matrix.sum()) if matrix.sum() else None,
                         "class_recall": [float(matrix[i, i]/s) if s else None for i, s in enumerate(support)]}
    return answer


def supervise(dataset, output):
    status = {"schema": "candidate_heads_cpu_lofo.v1", "completed": False, "exit_code": 1,
              "pid": os.getpid(), "started_utc": datetime.now(timezone.utc).isoformat(), "fits": [],
              "final_full121_fit": False, "training_requested": True}
    started, child = time.perf_counter(), None
    (output / "supervisor.pid").write_text(str(os.getpid())+"\n")
    def stop(signum, frame):
        raise KeyboardInterrupt(f"Termination signal {signum}")
    signal.signal(signal.SIGTERM, stop)
    try:
        xs, y, index, folds = inputs(dataset)
        del xs
        protocol = load(PROTOCOL)
        status.update(protocol_sha256=PROTOCOL_SHA, dataset_manifest_sha256=sha(dataset / "manifest.json"))
        oof = {"tcn": np.full((921, 2), np.nan), "mlp": np.full((921, 3), np.nan)}
        seen = {k: set() for k in oof}
        for fold in folds:
            for kind in ("tcn", "mlp"):
                remain = protocol["training"]["maximum_seconds_batch"]-(time.perf_counter()-started)
                require(remain > 0, "Whole batch time budget exhausted")
                folder = output / "folds" / f"{fold['fold_id']:02d}_{kind}"
                folder.mkdir(parents=True, exist_ok=False)
                job = {"dataset": str(dataset), "dataset_manifest_sha256": status["dataset_manifest_sha256"],
                       "protocol_sha256": PROTOCOL_SHA, "fold_id": fold["fold_id"], "kind": kind,
                       "held_out_family": fold["held_out_family"]}
                save(folder / "job.json", job)
                command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--fit-job", str(folder / "job.json")]
                attempt = {"fold_id": fold["fold_id"], "kind": kind, "held_out_family": fold["held_out_family"],
                           "fit_directory": folder.relative_to(output).as_posix(), "command": command, "status": "running"}
                status["fits"].append(attempt)
                print(f"Starting fold {fold['fold_id']} {kind}: {fold['held_out_family']}", flush=True)
                with (folder / "console.log").open("wb") as log:
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
                    attempt["pid"] = child.pid
                    save(output / "run_status.json", status)
                    try:
                        exit_code = child.wait(timeout=min(120, remain))
                    except subprocess.TimeoutExpired:
                        child.kill(); child.wait()
                        attempt.update(status="timeout", exit_code=child.returncode)
                        (folder / "actual_process_exit_code.txt").write_text(str(child.returncode)+"\n")
                        raise RuntimeError("Fit/batch hard timeout; no retry or shortened fit")
                (folder / "actual_process_exit_code.txt").write_text(str(exit_code)+"\n")
                attempt["exit_code"] = exit_code
                require(exit_code == 0, "Fit process failed; preserve run and stop")
                fit_status = load(folder / "fit_status.json")
                require(fit_status["completed"] and fit_status["exit_code"] == 0 and fit_status["epochs"] == 80, "Fit did not complete fixed epoch80")
                for name, digest in fit_status["output_sha256"].items():
                    require(sha(folder / name) == digest, "Fit output identity changed")
                with np.load(folder / "heldout_scores.npz", allow_pickle=False) as data:
                    rows, scores = data["row_indices"], data["probabilities"]
                    require(rows.tolist() == fold["held_out_rows"] and not seen[kind] & set(rows.tolist()), "OOF duplicate/wrong family rows")
                    seen[kind].update(rows.tolist())
                    oof[kind][rows] = scores
                attempt.update(status="completed", fit_status_sha256=sha(folder / "fit_status.json"), process_wall_seconds=fit_status["process_wall_seconds"])
                save(output / "run_status.json", status)
                child = None
        require(all(v == set(range(921)) for v in seen.values()), "Incomplete OOF prediction coverage")
        flags = deletion_flags(oof["tcn"], oof["mlp"])
        rows = []
        for i, row in enumerate(index):
            rows.append({"candidate_id": row["candidate_id"], "video_id": row["video_id"], "native_frame": row["native_frame"],
                         "held_out_family": row["camera_family"], "tcn_probabilities": oof["tcn"][i].tolist(),
                         "mlp_probabilities": oof["mlp"][i].tolist(), **{k: bool(v[i]) for k, v in flags.items()}})
        jsonl(output / "oof_predictions.jsonl", rows)
        groups = [r["camera_family"] for r in index]
        parent = np.asarray([r["p1_parent_member"] for r in index])
        report = {"schema": "candidate_heads_fixed_lofo_report.v1", "model_fits": 20, "epochs_per_fit": 80,
                  "final_full121_fit": False, "protocol_sha256": PROTOCOL_SHA,
                  "dataset_path": str(dataset), "dataset_manifest_sha256": status["dataset_manifest_sha256"],
                  "oof_predictions_sha256": sha(output / "oof_predictions.jsonl"),
                  "candidate_predictions": 921, "parent_events": int(parent.sum()),
                  "parent_deleted": {k: int((v & parent).sum()) for k, v in flags.items()},
                  "classification": {k: classification(y, oof[k], groups, n) for k, n in (("tcn", 2), ("mlp", 3))},
                  "fit_receipts": status["fits"], "supervised_unit": "candidate, not unique event", "event_scoring_performed": False,
                  "old_weights_loaded": False, "protected_content_read": False,
                  "limits": ["Conditional center type scores are not event localization/existence probability", "No interval_nll, event-frame shift, new release or cooldown recomputation", "Fixed source groups are approximate and not a new independent test", "CPU fit costs are not full video inference FPS"]}
        verify_dataset(dataset)
        save(output / "report.json", report)
        status.update(completed=True, exit_code=0, report_sha256=sha(output / "report.json"),
                      oof_predictions_sha256=report["oof_predictions_sha256"])
    except BaseException:
        status["traceback"] = traceback.format_exc()
        print(status["traceback"], flush=True)
    finally:
        if child is not None and child.poll() is None:
            child.kill(); child.wait()
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), process_wall_seconds=time.perf_counter()-started)
        save(output / "run_status.json", status)
        (output / "supervisor_exit_code.txt").write_text(str(status["exit_code"])+"\n")
    return status["exit_code"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--supervise", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--fit-job", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.fit_job:
        require(not a.execute and not a.supervise, "Invalid internal job invocation")
        return fit_worker(a.fit_job.resolve())
    require(a.dataset is not None and a.output is not None, "Dataset/output required")
    dataset, output = a.dataset.resolve(), a.output.resolve()
    if a.supervise:
        return supervise(dataset, output)
    inputs(dataset)  # All sealed identity/leakage checks precede any model import.
    require(not output.exists(), "Preserve prior training/plan output")
    output.mkdir(parents=True)
    plan = {"argv": sys.argv, "dataset": str(dataset), "dataset_manifest_sha256": sha(dataset / "manifest.json"),
            "protocol_sha256": PROTOCOL_SHA, "model_fits_planned": 20, "execute": a.execute,
            "final_full121_fit": False, "timeout_per_fit_seconds": 120, "timeout_batch_seconds": 1200}
    save(output / "plan.json", plan)
    if not a.execute:
        save(output / "run_status.json", {"completed": False, "plan_validated": True, "exit_code": 0,
             "model_fits": 0, "model_imports": 0, "optimizer_updates": 0})
        print(json.dumps({"plan_validated": True, "fits_started": 0, "output": str(output)}))
        return 0
    command = [sys.executable, "-u", "-B", str(Path(__file__).resolve()), "--dataset", str(dataset), "--output", str(output), "--supervise"]
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    options = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    with (output / "supervisor.log").open("wb") as log:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env, **options)
    save(output / "launch_receipt.json", {"argv": command, "pid": proc.pid, "launch_succeeded": True,
         "training_completed": False, "persistent_log": "supervisor.log", "supervisor_exit_record": "supervisor_exit_code.txt"})
    print(json.dumps({"launched_pid": proc.pid, "output": str(output), "completed": False}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
