"""Read saved final checkpoints; verify fixed execution and train/OOF classification.

No optimizer, fitting, normalization changes, thresholds, or event scoring.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import time
import numpy as np
import torch

from build_head_dataset import EXP, PROTOCOL, PROTOCOL_SHA, PACKAGE, load, lines, save, sha, require, verify_dataset
from participant.candidate_heads_2d_v001.normalization import VALIDITY
from participant.candidate_heads_2d_v001.inference import predict_scores
from participant.candidate_heads_2d_v001.models import TemporalContactHead, ThreeClassMLP


def metrics(y, probabilities, classes):
    require(len(y) == len(probabilities), "Metric rows differ")
    cm = np.zeros((classes, classes), dtype=np.int64)
    for truth, pred in zip(y, probabilities.argmax(1)):
        cm[int(truth), int(pred)] += 1
    support = cm.sum(1)
    return {"rows": int(support.sum()), "confusion_true_rows_predicted_columns": cm.tolist(),
            "class_support": support.tolist(), "accuracy": float(np.trace(cm)/support.sum()) if support.sum() else None,
            "class_recall": [float(cm[i, i]/s) if s else None for i, s in enumerate(support)]}


def array_stats(values):
    return {"minimum": float(min(values)), "maximum": float(max(values)), "mean": float(np.mean(values)),
            "sum": float(sum(values))}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    require(not a.output.exists(), "Preserve previous execution audit")
    started = time.perf_counter()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    require(str(torch.__version__) == "2.1.2+cpu", "Audit must use fixed CPU environment")
    run = a.run.resolve()
    status, report = load(run / "run_status.json"), load(run / "report.json")
    require(status["completed"] and status["exit_code"] == 0 and status["report_sha256"] == sha(run / "report.json"), "Completed training receipt mismatch")
    require(all((run / n).read_text().strip() == "0" for n in ("launcher_exit_code.txt", "supervisor_exit_code.txt")), "Actual outer/supervisor exit differs")
    require(report["model_fits"] == 20 and report["epochs_per_fit"] == 80 and not report["final_full121_fit"], "Training scope differs")
    require(report["protocol_sha256"] == PROTOCOL_SHA == sha(PROTOCOL), "Protocol changed")
    dataset = Path(report["dataset_path"])
    require(sha(dataset / "manifest.json") == report["dataset_manifest_sha256"] == status["dataset_manifest_sha256"], "Dataset manifest identity differs")
    verify_dataset(dataset)
    index = lines(dataset / "metadata/index.jsonl")
    folds = load(dataset / "splits/folds.json")["folds"]
    with np.load(dataset / "runtime/features.npz", allow_pickle=False) as data:
        xs = {"tcn": data["sequence_2d"].copy(), "mlp": data["summary_2d"].copy()}
    with np.load(dataset / "training/targets.npz", allow_pickle=False) as data:
        y = data["y"].copy()
    oof = lines(run / "oof_predictions.jsonl")
    require(sha(run / "oof_predictions.jsonl") == report["oof_predictions_sha256"] == status["oof_predictions_sha256"], "OOF hash differs")
    require([r["candidate_id"] for r in oof] == [r["candidate_id"] for r in index], "OOF row identity differs")
    expected_dirs = [f"{i:02d}_{kind}" for i in range(10) for kind in ("tcn", "mlp")]
    require(sorted(p.name for p in (run / "folds").iterdir()) == sorted(expected_dirs), "Unexpected or missing fit directory")
    fits, score_arrays = [], {}
    for kind, classes in (("tcn", 2), ("mlp", 3)):
        score_arrays[kind] = np.asarray([r[kind+"_probabilities"] for r in oof])
    pooled_training = {"tcn": np.zeros((2, 2), dtype=np.int64), "mlp": np.zeros((3, 3), dtype=np.int64)}
    seen = {"tcn": set(), "mlp": set()}
    before_sources = {str(p): sha(p) for p in [PROTOCOL, EXP / "code/train_2d_heads.py", *sorted(PACKAGE.glob("*.py"))]}
    for fold in folds:
        for kind, classes in (("tcn", 2), ("mlp", 3)):
            folder = run / "folds" / f"{fold['fold_id']:02d}_{kind}"
            fs, diag, norm, job = [load(folder / n) for n in ("fit_status.json", "fit_diagnostic.json", "normalization.json", "job.json")]
            require(fs["completed"] and fs["exit_code"] == 0 and fs["epochs"] == 80, "Unfinished fit")
            require(all((folder / n).read_text().strip() == "0" for n in ("worker_exit_code.txt", "actual_process_exit_code.txt")), "Actual worker exit differs")
            for name, digest in fs["output_sha256"].items():
                require(sha(folder / name) == digest, "Fit output hash differs: "+name)
            require(job["fold_id"] == fold["fold_id"] and job["kind"] == kind and job["held_out_family"] == fold["held_out_family"] and
                    job["dataset_manifest_sha256"] == report["dataset_manifest_sha256"] and job["protocol_sha256"] == PROTOCOL_SHA, "Fold job identity differs")
            with np.load(folder / "row_indices.npz", allow_pickle=False) as data:
                tr, ho = data["train_rows"].copy(), data["held_out_rows"].copy()
            require(tr.tolist() == fold["train_rows"][kind] and ho.tolist() == fold["held_out_rows"] and not set(tr) & set(ho), "Training/heldout indices differ")
            require(all(index[i]["camera_family"] != fold["held_out_family"] for i in tr) and
                    all(index[i]["camera_family"] == fold["held_out_family"] for i in ho), "Source family leakage")
            require(not seen[kind] & set(ho), "Repeated OOF row")
            seen[kind].update(ho)
            require(diag["training_rows"] == len(tr) and diag["class_counts"] == np.bincount(y[tr], minlength=classes).tolist(), "Training population differs")
            steps_per_epoch = math.ceil(len(tr)/128)
            epochs = lines(folder / "epochs.jsonl")
            require(len(epochs) == 80 and [r["epoch"] for r in epochs] == list(range(1, 81)), "Epoch log missing/reordered")
            require([r["optimizer_steps"] for r in epochs] == [steps_per_epoch*i for i in range(1, 81)] and
                    diag["optimizer_steps"] == steps_per_epoch*80 and diag["epochs"] == 80, "Optimizer update count differs")
            require(all(math.isfinite(r["training_online_ce"]) and r["elapsed_fit_seconds"] >= 0 for r in epochs), "Nonfinite training trace")
            require(diag["seed_reset"] == 20261103 and diag["checkpoint_selection"] == "fixed_epoch80" and not diag["validation_access_during_fit"] and
                    diag["torch_threads"] == 2 and diag["torch_interop_threads"] == 1, "Training configuration differs")
            require(0 < fs["process_wall_seconds"] <= 120 and 0 < diag["pure_fit_wall_seconds"] <= fs["process_wall_seconds"], "Fit timing outside budget")
            # Independently recompute statistics, without saving/fitting a replacement normalizer.
            xtr = xs[kind][tr]
            require(norm["training_rows"] == len(tr), "Normalization training population differs")
            for ch, mask in VALIDITY.items():
                values = xtr[..., ch][xtr[..., mask] == 1].astype(np.float64)
                mean = float(values.mean()) if len(values) else 0.
                sd = float(values.std(ddof=0)) if len(values) else 0.
                scale = sd if sd >= 1e-6 else 1.
                require(norm["valid_counts"][ch] == len(values) and math.isclose(norm["mean"][ch], mean, rel_tol=1e-12, abs_tol=1e-12) and
                        math.isclose(norm["scale"][ch], scale, rel_tol=1e-12, abs_tol=1e-12), "Normalizer was not computed from exact training subset")
            checkpoint = torch.load(folder / "model.pt", map_location="cpu", weights_only=True)
            require(checkpoint["kind"] == kind and checkpoint["epoch"] == 80 and checkpoint["seed"] == 20261103 and
                    checkpoint["protocol_sha256"] == PROTOCOL_SHA and checkpoint["normalization"] == norm and not checkpoint["old_weights_loaded"], "Checkpoint metadata differs")
            model = TemporalContactHead(23) if kind == "tcn" else ThreeClassMLP(27)
            require(checkpoint["classes"] == list(model.classes) and checkpoint["input_dim"] == model.input_dim, "Checkpoint class/dimension differs")
            model.load_state_dict(checkpoint["state_dict"], strict=True)
            train_scores = predict_scores(model, norm, xtr, kind)
            held_scores = predict_scores(model, norm, xs[kind][ho], kind)
            with np.load(folder / "heldout_scores.npz", allow_pickle=False) as data:
                require(np.array_equal(data["row_indices"], ho) and np.array_equal(data["probabilities"], held_scores), "Frozen checkpoint does not reproduce heldout scores exactly")
            require(np.array_equal(score_arrays[kind][ho], held_scores), "OOF differs from frozen checkpoint predictions")
            legal = (y[ho] >= 0) & (y[ho] < classes)
            train_metric, held_metric = metrics(y[tr], train_scores, classes), metrics(y[ho][legal], held_scores[legal], classes)
            require(train_metric["accuracy"] == diag["final_training_accuracy"], "Final training accuracy does not reproduce")
            train_ce = float(-np.log(np.maximum(train_scores[np.arange(len(tr)), y[tr]], np.finfo(np.float32).tiny)).mean())
            require(math.isclose(train_ce, diag["final_training_ce"], rel_tol=1e-6, abs_tol=1e-7), "Final training CE differs")
            recorded = report["classification"][kind][fold["held_out_family"]]
            require(held_metric["confusion_true_rows_predicted_columns"] == recorded["confusion_true_rows_predicted_columns"], "Reported source confusion differs")
            pooled_training[kind] += np.asarray(train_metric["confusion_true_rows_predicted_columns"])
            names = [*fs["output_sha256"], "fit_status.json", "console.log", "job.json", "actual_process_exit_code.txt", "worker_exit_code.txt"]
            fits.append({"fold_id": fold["fold_id"], "held_out_family": fold["held_out_family"], "kind": kind,
                         "epochs": 80, "optimizer_steps": diag["optimizer_steps"], "training_rows": len(tr),
                         "heldout_prediction_rows": len(ho), "heldout_eligible_rows": int(legal.sum()),
                         "training_classification": train_metric, "heldout_classification": held_metric,
                         "train_minus_heldout_accuracy": train_metric["accuracy"]-held_metric["accuracy"],
                         "training_ce": train_ce, "final_minibatch_gradient_norm": diag["final_minibatch_gradient_norm"],
                         "pure_fit_wall_seconds": diag["pure_fit_wall_seconds"], "process_wall_seconds": fs["process_wall_seconds"],
                         "fit_directory": folder.relative_to(EXP).as_posix(),
                         "artifacts_sha256": {name: sha(folder / name) for name in names}})
    require(all(v == set(range(921)) for v in seen.values()), "Incomplete all-candidate OOF coverage")
    summary = {}
    for kind, classes in (("tcn", 2), ("mlp", 3)):
        rows = [r for r in fits if r["kind"] == kind]
        legal = (y >= 0) & (y < classes)
        overall = metrics(y[legal], score_arrays[kind][legal], classes)
        require(overall["confusion_true_rows_predicted_columns"] == report["classification"][kind]["overall"]["confusion_true_rows_predicted_columns"], "Overall confusion differs")
        pcm = pooled_training[kind]
        summary[kind] = {"fits": 10, "total_optimizer_steps": sum(r["optimizer_steps"] for r in rows),
            "training_accuracy_across_fits": array_stats([r["training_classification"]["accuracy"] for r in rows]),
            "pooled_training_confusion_repeated_rows": pcm.tolist(), "pooled_training_rows_with_repetition": int(pcm.sum()),
            "pooled_training_accuracy_not_generalization": float(np.trace(pcm)/pcm.sum()), "OOF_classification": overall,
            "source_accuracy_range": array_stats([r["heldout_classification"]["accuracy"] for r in rows]),
            "pure_fit_seconds": array_stats([r["pure_fit_wall_seconds"] for r in rows]),
            "process_seconds": array_stats([r["process_wall_seconds"] for r in rows])}
    require(before_sources == {p: sha(p) for p in before_sources}, "Frozen source changed during audit")
    require(status["process_wall_seconds"] <= 1200, "Batch exceeded frozen budget")
    doc = {"schema": "candidate_head_training_execution_audit.v1", "passed": True,
        "auditor": "/root/coverage19_b", "created_utc": datetime.now(timezone.utc).isoformat(),
        "run": run.relative_to(EXP).as_posix(), "scope": "Fixed candidate center type classification, current allowed121 only",
        "verified": {"completed_fits": 20, "epochs_each": 80, "total_epochs": 1600,
            "optimizer_updates": sum(r["optimizer_steps"] for r in fits), "outer_exit_code": 0, "supervisor_exit_code": 0,
            "all_worker_actual_exit_codes": 0, "training_group_overlap": False,
            "OOF_candidates_each_head": 921, "unique_allowed_videos": 121, "normalization_train_subset_recomputed_matches": True,
            "heldout_scores_exactly_reproduced_from_final_checkpoints": True, "all_required_artifact_hashes_verified": True,
            "checkpoint_epoch_selection": "fixed_epoch80", "final_full121_fit": False},
        "training_process_wall_seconds": status["process_wall_seconds"], "models": summary, "fits": fits,
        "run_artifacts_sha256": {n: sha(run / n) for n in ("report.json", "run_status.json", "oof_predictions.jsonl", "supervisor.log", "launch_receipt.json", "launcher_exit_code.txt", "supervisor_exit_code.txt")},
        "protocol_sha256": PROTOCOL_SHA, "dataset_manifest_sha256": report["dataset_manifest_sha256"],
        "source_sha256": {Path(p).relative_to(EXP).as_posix(): v for p, v in before_sources.items()},
        "audit_code_sha256": sha(Path(__file__)), "audit_wall_seconds": time.perf_counter()-started,
        "audit_operations": {"checkpoint_loads": 20, "CPU_prediction_passes": 40, "optimizer_updates": 0,
                             "saved_normalizers_modified": False, "training_restarted": False, "event_scoring": False, "SSH": False},
        "interpretation_limits": ["Training confusion is in-sample; repeated across nine folds and never a generalization score",
            "OOF source-family classification is development evidence on fixed candidate population, not an unseen independent test",
            "Train-versus-heldout gaps indicate fitting/source mismatch combined; they do not isolate one causal mechanism",
            "The candidate TCN has two conditional classes and does not localize a unique event frame or model background",
            "Provisional background/coverage rely on original completion declarations and frozen uncertainty exclusions",
            "No additional epochs, thresholds, hyperparameters, final full121 model, default replacement or public/protected evaluation"]}
    save(a.output, doc)
    print(json.dumps({"passed": True, "fits": 20, "optimizer_updates": doc["verified"]["optimizer_updates"],
         "training_seconds": doc["training_process_wall_seconds"],
         "heads": {k: {"training_accuracy_range": v["training_accuracy_across_fits"], "oof": v["OOF_classification"],
                        "source_accuracy_range": v["source_accuracy_range"]} for k, v in summary.items()},
         "output_sha256": sha(a.output)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
