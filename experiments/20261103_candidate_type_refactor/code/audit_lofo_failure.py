"""Read-only saved-model diagnostics. No fitting or decision-threshold search."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import time

import numpy as np


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
RUN = HERE / "runs/lofo_v001"
CLASSES = ["table_contact", "racket_hit", "background"]
ID = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')
OFFSETS = [-.16, -.12, -.08, -.04, 0., .04, .08, .12, .16]
CHANNELS = ["valid", "actual_dt_div_0.16", "relative_x_div_width", "relative_y_div_height", "confidence"]


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def no_fit(*args, **kwargs):
    raise AssertionError("Fitting is forbidden in this diagnosis")


def matrix_metrics(confusion):
    support = confusion.sum(axis=1)
    recall = np.divide(np.diag(confusion), support, out=np.zeros(3), where=support > 0)
    return {"n": int(confusion.sum()), "confusion_true_rows_predicted_columns": confusion.tolist(),
            "support": support.tolist(), "accuracy": float(np.trace(confusion) / confusion.sum()),
            "recall": [float(r) if n else None for r, n in zip(recall, support)],
            "balanced_accuracy_present_classes": float(recall[support > 0].mean())}


def classify(targets, scores):
    assert len(targets) and scores.shape == (len(targets), 3)
    assert np.isfinite(scores).all() and np.all((scores >= 0.) & (scores <= 1.))
    assert np.allclose(scores.sum(axis=1), 1., rtol=0., atol=4. * np.finfo(np.float64).eps)
    predicted = scores.argmax(axis=1)
    confusion = np.zeros((3, 3), dtype=np.int64)
    np.add.at(confusion, (targets, predicted), 1)
    result = matrix_metrics(confusion)
    loss = -np.log(np.maximum(scores[np.arange(len(targets)), targets], 1e-300))
    result.update({"prediction_counts": confusion.sum(axis=0).tolist(),
                   "mean_cross_entropy": float(loss.mean()),
                   "balanced_class_mean_cross_entropy": float(np.mean([loss[targets == k].mean() for k in range(3) if np.any(targets == k)])),
                   "mean_scores_by_true_class": [scores[targets == k].mean(axis=0).tolist() if np.any(targets == k) else None for k in range(3)]})
    return result, confusion


def z_summary(z):
    absolute = np.abs(z)
    return {"all_finite": bool(np.isfinite(z).all()), "maximum_absolute_z": float(absolute.max()),
            "p99_absolute_z": float(np.quantile(absolute, .99)),
            "cell_fraction_absolute_z_gt5": float(np.mean(absolute > 5.)),
            "row_fraction_any_absolute_z_gt5": float(np.mean(np.any(absolute > 5., axis=1))),
            "row_fraction_any_absolute_z_gt10": float(np.mean(np.any(absolute > 10., axis=1)))}


def normalization(model, train_x, held_x):
    mean, scale = np.array(model["mean"]), np.array(model["scale"])
    raw_std = train_x.std(axis=0, ddof=0)
    expected_scale = raw_std.copy(); expected_scale[expected_scale < 1e-6] = 1.
    assert np.array_equal(mean, train_x.mean(axis=0))
    assert np.array_equal(scale, expected_scale)
    assert np.isfinite(mean).all() and np.isfinite(scale).all() and np.all(scale > 0.)
    train_z, held_z = (train_x - mean) / scale, (held_x - mean) / scale
    maximum = np.abs(held_z).max(axis=0)
    top = []
    for index in np.argsort(-maximum, kind="stable")[:5]:
        index = int(index)
        top.append({"feature_index": index, "slot_offset_seconds": OFFSETS[index // 5],
                    "channel": CHANNELS[index % 5], "heldout_max_absolute_z": float(maximum[index]),
                    "training_raw_min": float(train_x[:, index].min()), "training_raw_max": float(train_x[:, index].max()),
                    "heldout_raw_min": float(held_x[:, index].min()), "heldout_raw_max": float(held_x[:, index].max()),
                    "training_scale": float(scale[index])})
    outside = (held_x < train_x.min(axis=0)) | (held_x > train_x.max(axis=0))
    small = raw_std < 1e-6
    return {"mean_exactly_matches_train_only": True, "scale_exactly_matches_train_only_ddof0": True,
            "all_model_parameters_finite": all(np.isfinite(model[k]).all() for k in ("mean", "scale", "weights", "bias")),
            "small_std_replaced_feature_count": int(small.sum()),
            "small_std_training_features_nonconstant_on_holdout": np.where(small & (np.ptp(held_x, axis=0) > 1e-6))[0].tolist(),
            "scale_min": float(scale.min()), "scale_max": float(scale.max()),
            "training": z_summary(train_z), "heldout": z_summary(held_z),
            "heldout_cell_fraction_outside_training_minmax": float(outside.mean()),
            "heldout_row_fraction_any_feature_outside_training_minmax": float(np.any(outside, axis=1).mean()),
            "largest_heldout_standardized_features": top}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=HERE / "analysis/lofo_failure_audit_v001.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Never overwrite an earlier diagnosis")
    start = time.perf_counter(); hashes = {}
    seal_path = HERE / "analysis/execution_v001.json"; seal = load(seal_path)
    hashes[seal_path.relative_to(ROOT).as_posix()] = sha(seal_path)
    def sealed(key):
        item = seal["sources"][key]; path = ROOT / item["path"]
        assert sha(path) == item["sha256"], key
        hashes[item["path"]] = item["sha256"]
        return path
    allowed = set(load(sealed("development"))["video_ids"])
    protected = set(load(sealed("protected_ids"))["video_ids"])
    assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
    status = load(RUN / "run_status.json")
    assert status["completed"] and status["exit_code"] == 0 and sha(RUN / "report.json") == status["report_sha256"]
    hashes[(RUN / "report.json").relative_to(ROOT).as_posix()] = status["report_sha256"]
    report = load(RUN / "report.json")
    assert report["model_fits"] == 10 and report["final_model"] is None and not report["advance_to_runtime_trial"]
    assert report["execution_seal_sha256"] == sha(seal_path)
    def artifact(name):
        path = RUN / name; expected = report["artifacts_sha256"][name]
        assert sha(path) == expected, name
        hashes[path.relative_to(ROOT).as_posix()] = expected
        return path
    with np.load(sealed("dataset"), allow_pickle=False) as archive:
        video_ids = archive["video_id"].astype(str)
        assert len(video_ids) == 921 and set(video_ids) <= allowed and not set(video_ids) & protected
        fields = {key: archive[key].copy() for key in archive.files}
    X, y = fields["X"], fields["y"]
    eligible, context = fields["eligible"], fields["context_sufficient"]
    family, frames = fields["camera_family"].astype(str), fields["native_frame"]
    assert X.shape == (921, 45) and X.dtype == np.float64 and np.isfinite(X).all()
    assert eligible.dtype == context.dtype == np.bool_ and np.all(~eligible | context)
    assert np.all(np.isin(y[eligible], (0, 1, 2)))
    ids = {(str(vid), int(frame)): i for i, (vid, frame) in enumerate(zip(video_ids, frames))}
    assert len(ids) == 921
    records = []
    with sealed("candidate_records").open("rb") as stream:
        for raw in stream:
            matches = ID.findall(raw)
            assert len(matches) == 1 and matches[0].decode("ascii") in allowed
            record = json.loads(raw); index = len(records)
            assert record["row_index"] == index and ids[(record["video_id"], record["native_frame"])] == index
            assert record["eligible"] == bool(eligible[index]) and record["label"] == int(y[index])
            records.append(record)
    assert len(records) == 921
    spec = importlib.util.spec_from_file_location("linear_failure_diagnostic", sealed("linear"))
    linear = importlib.util.module_from_spec(spec); spec.loader.exec_module(linear)
    linear.fit = no_fit
    oof = np.load(artifact("oof_scores.npy"), allow_pickle=False)
    assert oof.shape == (921, 3) and np.isfinite(oof).all()
    folds = []; train_total = np.zeros((3, 3), dtype=np.int64); held_total = train_total.copy()
    train_exposures = np.zeros(921, dtype=np.int64); held_exposures = train_exposures.copy()
    group_names = sorted(set(family)); assert len(group_names) == 10
    for group in group_names:
        receipt = load(artifact("folds/" + group + ".json"))
        model_path = artifact("weights/" + group + ".json"); model = load(model_path)
        assert receipt["model_sha256"] == sha(model_path)
        train = eligible & (family != group); test = family == group; held = test & eligible
        assert np.array_equal(receipt["training_indices"], np.where(train)[0])
        assert np.array_equal(receipt["held_out_indices"], np.where(test)[0])
        assert model["training_sample_count"] == int(train.sum()) and model["completed_steps"] == 400
        assert model["training_class_counts"] == np.bincount(y[train], minlength=3).tolist()
        assert model["config"] == dict(linear.CONFIG)
        np.testing.assert_array_equal(model["training_class_weights"], train.sum() / (3. * np.bincount(y[train], minlength=3)))
        train_scores = linear.predict_scores(model, X[train])
        test_context = test & context
        restored_scores = linear.predict_scores(model, X[test_context])
        assert np.array_equal(restored_scores, oof[test_context]), "Saved OOF scores changed"
        train_metric, train_cm = classify(y[train], train_scores)
        held_metric, held_cm = classify(y[held], oof[held])
        train_total += train_cm; held_total += held_cm
        train_exposures[train] += 1; held_exposures[held] += 1
        folds.append({"camera_family": str(group), "training": train_metric, "heldout": held_metric,
                      "heldout_minus_training_accuracy": held_metric["accuracy"] - train_metric["accuracy"],
                      "normalization": normalization(model, X[train], X[held]),
                      "saved_final_training_objective": receipt["diagnostics"]["final_training_objective"],
                      "saved_final_gradient_l2_norm": receipt["diagnostics"]["final_gradient_l2_norm"],
                      "saved_oof_predictions_exactly_reproduced": True})
    assert np.all(train_exposures[eligible] == 9) and np.all(held_exposures[eligible] == 1)
    assert not train_exposures[~eligible].any() and not held_exposures[~eligible].any()
    margin = np.maximum(oof[:, 1], oof[:, 2]) - oof[:, 0]
    removed_mask = fields["p1_member"] & context & (margin > 1e-9)
    removals = load(artifact("P1/oof_removed.json"))
    saved_removed = {(row["event"]["clip_id"], row["event"]["native_frame_id"]) for row in removals}
    assert all(vid in allowed for vid, _ in saved_removed)
    assert saved_removed == {key for key, index in ids.items() if removed_mask[index]}
    baseline = load(sealed("P1_reference"))
    baseline_outcomes = {(row["clip_id"], row["native_frame_id"]): row["assessment"] for row in baseline["event_outcomes"]}
    assert all(vid in allowed for vid, _ in baseline_outcomes)
    assert set(baseline_outcomes) == {key for key, index in ids.items() if fields["p1_member"][index]}
    removed_types = Counter(); removed_assessments = Counter(); assessment_winners = Counter(); table_type_winners = Counter()
    qualification = Counter(); excluded_reasons = Counter()
    for key, index in ids.items():
        if not removed_mask[index]:
            continue
        label = CLASSES[int(y[index])] if eligible[index] else "excluded_from_fit"
        winner = CLASSES[int(oof[index].argmax())]
        assessment = baseline_outcomes[key]
        removed_types[label] += 1; removed_assessments[assessment] += 1
        assessment_winners[assessment + " -> " + winner] += 1
        qualification[records[index]["center_qualification"]] += 1
        if label == "table_contact":
            table_type_winners[winner] += 1
        if not eligible[index]:
            excluded_reasons.update(records[index]["exclusion_reasons"])
    type_gate = {}
    for k, label in enumerate(CLASSES):
        mask = fields["p1_member"] & eligible & (y == k)
        type_gate[label] = {"eligible_parent_count": int(mask.sum()), "removed": int((mask & removed_mask).sum()),
                            "removal_fraction": float((mask & removed_mask).sum() / mask.sum()) if mask.any() else None}
    result = {
        "schema": "saved-lofo-failure-audit-v001", "created_utc": datetime.now(timezone.utc).isoformat(),
        "reviewer": "/root/coverage19_b", "classes": CLASSES,
        "scope": "Frozen development121 only; saved ten fold weights, no fitting and no changed decision threshold",
        "input_hashes": hashes, "audit_code_sha256": sha(Path(__file__)),
        "sample_count": len(X), "eligible_count": int(eligible.sum()),
        "pooled_training": matrix_metrics(train_total), "pooled_heldout": matrix_metrics(held_total),
        "training_pool_semantics": "Each eligible sample appears nine times, once for each fold where it is in training. These are in-sample diagnostics, not independent predictions.",
        "heldout_pool_semantics": "Each eligible sample appears exactly once with its family excluded from fitting and normalization.",
        "mean_fold_training_accuracy": float(np.mean([f["training"]["accuracy"] for f in folds])),
        "mean_fold_heldout_accuracy": float(np.mean([f["heldout"]["accuracy"] for f in folds])),
        "folds": folds,
        "p1_gate": {"parent_count": int(fields["p1_member"].sum()), "removed_count": int(removed_mask.sum()),
                    "retained_count": int(fields["p1_member"].sum() - removed_mask.sum()),
                    "insufficient_context_retained": int((fields["p1_member"] & ~context).sum()),
                    "removed_by_eligible_type": dict(removed_types), "eligible_type_removal_rates": type_gate,
                    "removed_by_original_temporal_assessment": dict(removed_assessments),
                    "original_assessment_to_classification_winner": dict(assessment_winners),
                    "eligible_table_removal_winners": dict(table_type_winners),
                    "removed_by_center_qualification": dict(qualification),
                    "excluded_fit_removed_reason_counts": dict(excluded_reasons),
                    "saved_removed_set_exactly_reproduced": True,
                    "note": "Original temporal assessment is from the parent matching. It need not equal the net TP/FP difference after matching the retained predictions again. Excluded type labels are never treated as target negatives."},
        "checks": {"all_features_and_parameters_finite": True, "all_prediction_scores_finite_and_normalized": True,
                   "train_only_mean_scale_exact_for_all_folds": True, "saved_oof_all_context_rows_exactly_reproduced": True,
                   "train_and_heldout_indices_exact_for_all_folds": True,
                   "fold_training_classes_and_inverse_weights_exact": True},
        "interpretation_limits": [
            "Poor training-side classification shows the failure is not solely a held-out-family generalization gap. It does not by itself isolate feature insufficiency, linear capacity, fixed L2 or equal-class-weight loss tradeoffs.",
            "Held-out deterioration is heterogeneous across families. Approximate source groups and small class supports limit causal claims about camera changes.",
            "The saved final gradient norms and objectives diagnose the frozen completed optimization; this audit does not infer that extra steps or a changed hyperparameter would improve it.",
            "Absolute z thresholds 5/10 are descriptive bins only. No input clipping, inference threshold or model parameter has been changed.",
            "Classification diagnostics use only eligible center labels, whereas the temporal evaluation includes its independently frozen coverage and exclusion rules. Neither is an independent confirmation result."
        ],
        "new_fit_calls": 0, "saved_model_predict_calls": 20, "threshold_changes": 0, "parameter_searches": 0,
        "protected_payload_reads": 0, "gpu_calls": 0, "ssh_calls": 0, "wall_seconds": time.perf_counter() - start,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False); stream.write("\n")
    print(json.dumps({"output": str(args.output), "training": result["pooled_training"],
                      "heldout": result["pooled_heldout"], "p1_gate": result["p1_gate"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
