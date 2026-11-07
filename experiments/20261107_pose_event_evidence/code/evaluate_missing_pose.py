"""Extend the frozen20 source-held-out models to263 newly measured pose frames.

Old921 OOF probabilities are reused exactly. No training, normalization fit,
threshold search, visual forward pass, server access or protected data is used.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = EXP / "runs/lofo_v001"
PREPARED = EXP / "runs/missing_pose_preparation_v001"
DENSE = ROOT / "experiments/20261105_coverage_aware_events/runs/dataset_v001"
ORIGINAL_PROBE = ROOT / "experiments/20261103_pose_evidence_probe/code/pose_probe.py"
ARMS = ("trajectory_only", "trajectory_pose")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


training = load_module("missing_pose_frozen_training", EXP / "code/train_evaluate.py")
read, save, sha = training.read, training.save, training.sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def frozen_inputs():
    """Check the prepared frame routing and old seals without model forward."""
    source_seal = read(OLD / "source_seal.json")
    for name, digest in source_seal.items():
        require(sha(ROOT / name) == digest, "Frozen training source changed: " + name)
    run_status, report = read(OLD / "run_status.json"), read(OLD / "report.json")
    require(run_status["completed"] and run_status["exit_code"] == 0 and run_status["fits_completed"] == 20,
            "Original20 fits incomplete")
    require(report["training_fits"] == 20 and len(report["fits"]) == 20, "Expected20 frozen fit receipts")
    protocol = read(EXP / "protocol_v001.json")
    require(tuple(protocol["model"]["arms"]) == ARMS, "Frozen arms differ")
    index, _, _, reliability, folds = training.load_data()
    has_pose = reliability.sum(1) > 0
    fold_by_family = {f["held_out_family"]: f for f in folds}
    require(len(fold_by_family) == 10, "Expected ten distinct held-out sources")
    original_keys = {(r["video_id"], r["native_frame_id"]) for r in index}
    prepared_receipt = read(PREPARED / "receipt.json")
    manifest_path = PREPARED / "inputs_v001.json"
    require(sha(manifest_path) == prepared_receipt["manifest_sha256"], "Missing-frame manifest changed")
    manifest = read(manifest_path)
    probe = load_module("missing_pose_original_probe", ORIGINAL_PROBE)
    probe.validate_manifest(manifest, expected_count=263, expected_smoke=10, expected_videos=121)
    allowed = set(read(training.ref.ALLOWED)["video_ids"])
    require(set(manifest["allowed_video_ids"]) == allowed and len(allowed) == 121, "Development121 differs")
    targets = manifest["candidates"]
    target_keys = {(r["video_id"], r["native_frame_id"]) for r in targets}
    require(len(target_keys) == 263 and not original_keys & target_keys, "New pose frames overlap old921")
    mapping = read(training.DATA / "dense_output_mapping.json")["current_outputs"]
    missing_keys = {(r["video_id"], r["frame_id"]) for r in mapping if not r["exact_frame_covered"]}
    require(missing_keys == target_keys and len(mapping) == 763, "Not the exact263 uncovered output frames")
    parent = read(training.CONTROL / "predictions.json")
    parent_keys = {(p["clip_id"], p["native_frame_id"]) for p in parent}
    require(len(parent_keys) == len(parent) == 763 and parent_keys <= original_keys | target_keys,
            "Extended routing does not cover all763 parent outputs")
    require(len(parent_keys & original_keys) == 500, "Original pose output coverage changed")
    dense_manifest = read(DENSE / "manifest.json")
    for name in ("index.jsonl", "features.npz"):
        require(sha(DENSE / name) == dense_manifest["output_sha256"][name], "Frozen dense cache changed")
    dense_rows = training.ref.lines(DENSE / "index.jsonl")
    dense_by_key = {(r["video_id"], r["native_frame"]): r for r in dense_rows}
    require(len(dense_by_key) == 17028 and {r["video_id"] for r in dense_rows} <= allowed,
            "Dense cache is not development17028")
    with np.load(DENSE / "features.npz", allow_pickle=False) as archive:
        dense_summary = archive["summary"]
    new_summary, new_index = [], []
    for i, row in enumerate(targets):
        center = dense_by_key[(row["video_id"], row["native_frame_id"])]
        require(center["native_pts_seconds"] == row["pts_seconds"]
                and center["camera_family"] == row["camera_family"]
                and center["width"] == row["width"] and center["height"] == row["height"]
                and all(center["center_observation"][k] == row["ball"][k] for k in ("x", "y", "conf")),
                "Exact263 dense feature identity differs")
        fold = fold_by_family[row["camera_family"]]
        require(row["video_id"] in fold["held_out_video_ids"] and row["video_id"] not in fold["train_video_ids"],
                "New frame routed to a training-source model")
        new_index.append(dict(row_index=921 + i, extension_row_index=i, candidate_id=row["candidate_id"],
            video_id=row["video_id"], native_frame_id=row["native_frame_id"], pts_seconds=row["pts_seconds"],
            width=row["width"], height=row["height"], ball=row["ball"], source_family=row["camera_family"],
            fold_id=fold["fold_id"], summary_source_row_index=center["row_index"], origin="missing_pose_extension"))
        new_summary.append(dense_summary[center["row_index"]])
    new_summary = np.asarray(new_summary, dtype=np.float64)
    require(new_summary.shape == (263, 44) and np.isfinite(new_summary).all(), "Invalid exact263 summary44")
    receipts = {(r["arm"], r["fold_id"]): r for r in report["fits"]}
    old_probabilities, assets = {}, {}
    frozen_files = [Path(__file__), EXP / "code/train_evaluate.py", OLD / "source_seal.json", OLD / "report.json",
        OLD / "run_status.json", manifest_path, PREPARED / "receipt.json", ORIGINAL_PROBE,
        DENSE / "index.jsonl", DENSE / "features.npz", DENSE / "manifest.json"]
    for arm in ARMS:
        path = OLD / (arm + "_oof_probabilities.npy")
        probabilities = np.load(path, allow_pickle=False)
        require(probabilities.shape == (921, 3) and np.isfinite(probabilities).all(), "Invalid original OOF probabilities")
        seen = np.zeros(921, dtype=int)
        frozen_files.append(path)
        for fold in folds:
            directory = OLD / "fits" / arm / f"{fold['fold_id']:02d}"
            receipt = read(directory / "fit_result.json")
            require(receipt == receipts[(arm, fold["fold_id"])], "Fit receipt differs from completed report")
            require(receipt["held_out_family"] == fold["held_out_family"], "Fit source mismatch")
            for name, key in (("model.pt", "model_sha256"), ("normalization.json", "normalization_sha256")):
                require(sha(directory / name) == receipt[key], "Frozen model/normalization changed")
                assets[(directory / name).relative_to(ROOT).as_posix()] = receipt[key]
            held = np.load(directory / "held_rows.npy", allow_pickle=False)
            saved = np.load(directory / "held_probabilities.npy", allow_pickle=False)
            require(np.array_equal(held, fold["held_out_rows"]) and np.array_equal(probabilities[held], saved),
                    "Global921 OOF probabilities differ from frozen held-fold export")
            require(read(directory / "training_membership.json")["rows"] == fold["train_rows"],
                    "Original training membership changed")
            seen[held] += 1
            frozen_files.extend(directory / name for name in ("fit_result.json", "model.pt", "normalization.json",
                "held_rows.npy", "held_probabilities.npy", "training_membership.json"))
        require(np.all(seen == 1), "Original921 OOF fold coverage differs")
        old_probabilities[arm] = probabilities
        frozen_files.extend(OLD / "evaluation" / arm / name for name in
                            ("predictions.json", "strict.json", "tolerance40ms.json", "deleted_outputs.json"))
    frozen_files.extend(ROOT / name for name in source_seal)
    seal = {str(path.resolve()): sha(path) for path in set(frozen_files)}
    check_report = dict(passed=True, original_pose_rows=921, new_manifest_rows=263, source_folds=10,
        frozen_models=20, original_output_coverage=500, extended_output_coverage=763,
        exact_new_summary_rows=263, original_OOF_fold_exports_identical=True, no_old_new_frame_overlap=True,
        heldout_source_routing_exact=True, model_and_normalization_sha256=assets,
        original_probability_sha256={arm: sha(OLD / (arm + "_oof_probabilities.npy")) for arm in ARMS},
        manifest_sha256=sha(manifest_path), input_and_source_sha256=seal,
        classifier_forward_calls=0, visual_model_forwards=0, scoring_runs=0, training_runs=0, network_calls=0)
    return dict(index=index, old_has_pose=has_pose, folds=folds, targets=targets, new_index=new_index,
                new_summary=new_summary, old_probabilities=old_probabilities, parent=parent,
                manifest=manifest, probe=probe, check_report=check_report, seal=seal)


def new_pose_features(context, pose_path):
    raw_rows = training.ref.lines(pose_path)
    require(len(raw_rows) == 263, "New raw pose output must contain263 rows")
    by_id = {}
    for row in raw_rows:
        require(row["candidate_id"] not in by_id, "Duplicate new pose candidate")
        by_id[row["candidate_id"]] = row
    require(set(by_id) == {r["candidate_id"] for r in context["targets"]}, "New pose IDs differ from frozen manifest")
    feature_module = training.module("missing_pose_fixed_features", training.PACKAGE / "features.py")
    features, weights = [], []
    for target, index in zip(context["targets"], context["new_index"]):
        row = by_id[target["candidate_id"]]
        require(all(row[k] == target[k] for k in ("video_id", "native_frame_id", "pts_seconds", "rgb_sha256",
                "width", "height", "ball", "camera_family")), "New pose native/RGB/ball identity differs")
        count = context["probe"].validate_pose_output(row["raw"], row.get("tensor_shapes"))
        require(count == row["person_count"], "Raw person count differs")
        raw = row["raw"]
        persons = [dict(person_index=i, box_xyxy=raw["boxes"][i], label=raw["labels"][i], score=raw["scores"][i],
                        keypoints=raw["keypoints"][i], keypoint_scores=raw["keypoints_scores"][i]) for i in range(count)]
        x, w = feature_module.person_features(index, persons)
        features.append(x); weights.append(w)
    return feature_module.pad_persons(features, weights)


def execute(context, pose_path, output, state):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    context["seal"][str(pose_path.resolve())] = sha(pose_path)
    people, reliability = new_pose_features(context, pose_path)
    has_pose = np.concatenate([context["old_has_pose"], reliability.sum(1) > 0])
    all_index = context["index"] + context["new_index"]
    model_module = training.module("missing_pose_fixed_model", training.PACKAGE / "model.py")
    trajectory_features = training.ref.runtime_modules()[2]
    people_tensor, reliability_tensor = torch.from_numpy(people), torch.from_numpy(reliability)
    all_probabilities = {}
    for arm in ARMS:
        new_probabilities = np.full((263, 3), np.nan, dtype=np.float32)
        seen = np.zeros(263, dtype=int)
        for fold in context["folds"]:
            indices = np.asarray([i for i, r in enumerate(context["new_index"])
                                  if r["source_family"] == fold["held_out_family"]], dtype=np.int64)
            directory = OLD / "fits" / arm / f"{fold['fold_id']:02d}"
            norm = read(directory / "normalization.json")
            z = torch.from_numpy(trajectory_features.transform(context["new_summary"][indices], norm))
            checkpoint = torch.load(directory / "model.pt", map_location="cpu", weights_only=True)
            require(checkpoint["held_out_family"] == fold["held_out_family"]
                    and checkpoint["use_pose"] == (arm == "trajectory_pose")
                    and checkpoint["epoch"] == 80, "Frozen checkpoint mode/source/epoch differs")
            model = model_module.PoseEventModel(use_pose=checkpoint["use_pose"]).cpu().eval()
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            with torch.inference_mode():
                for start in range(0, len(indices), 128):
                    part = indices[start:start + 128]
                    state["classifier_forward_calls"] += 1
                    new_probabilities[part] = torch.softmax(model(z[start:start + len(part)],
                        people_tensor[part], reliability_tensor[part]), -1).numpy()
            seen[indices] += 1
        require(np.all(seen == 1) and np.isfinite(new_probabilities).all(), "New263 held-out probabilities incomplete")
        combined = np.concatenate([context["old_probabilities"][arm], new_probabilities], axis=0)
        require(np.array_equal(combined[:921], context["old_probabilities"][arm]), "Old OOF values changed")
        np.save(output / (arm + "_new_probabilities.npy"), new_probabilities)
        np.save(output / (arm + "_combined_probabilities.npy"), combined)
        all_probabilities[arm] = combined
    save(output / "extended_pose_index.json", all_index)
    np.save(output / "has_valid_pose.npy", has_pose)
    row_by_key = {(r["video_id"], r["native_frame_id"]): i for i, r in enumerate(all_index)}
    prepared_predictions, deletions = {}, {}
    for arm in ARMS:
        probabilities = all_probabilities[arm]
        rejected = model_module.rejection_mask(probabilities, has_pose)
        previous_predictions, current_predictions, deleted = [], [], []
        for prediction in context["parent"]:
            key = (prediction["clip_id"], prediction["native_frame_id"])
            i = row_by_key[key]
            if i >= 921 or not rejected[i]:
                previous_predictions.append(prediction)
            if rejected[i]:
                deleted.append(dict(video_id=key[0], frame_id=key[1], pose_row=i,
                    origin="old921" if i < 921 else "new263", has_valid_pose=bool(has_pose[i]),
                    source_family=all_index[i]["source_family"], probabilities=probabilities[i].tolist()))
            else:
                current_predictions.append(prediction)
        require(previous_predictions == read(OLD / "evaluation" / arm / "predictions.json"),
                "Frozen old500 output decisions do not reproduce exactly")
        save(output / arm / "predictions.json", current_predictions)
        prepared_predictions[arm], deletions[arm] = current_predictions, deleted
    # The only new event-scoring calls follow complete frozen prediction export.
    scorer = training.module("missing_pose_frozen_scorer", training.ref.SCORER)
    timeline = read(training.ref.TIMELINE)
    allowed = set(read(training.ref.ALLOWED)["video_ids"])
    require({c["clip_id"] for c in timeline["clips"]} == allowed, "Evaluation timeline outside development121")
    baseline = {label: read(training.CONTROL / (label + ".json")) for label in ("strict", "tolerance40ms")}
    parent_assessments = {(p["clip_id"], p["native_frame_id"]): p["assessment"]
                          for p in baseline["strict"]["event_outcomes"]}
    details = {}
    for arm in ARMS:
        deleted = deletions[arm]
        for row in deleted:
            row["parent_assessment"] = parent_assessments[(row["video_id"], row["frame_id"])]
        save(output / arm / "deleted_outputs.json", deleted)
        old_deleted = [r for r in deleted if r["origin"] == "old921"]
        new_deleted = [r for r in deleted if r["origin"] == "new263"]
        result = dict(deleted_outputs=len(deleted), old921_deletions=len(old_deleted), new263_deletions=len(new_deleted),
            deleted_parent_assessments=dict(Counter(r["parent_assessment"] for r in deleted)),
            new263_deleted_parent_assessments=dict(Counter(r["parent_assessment"] for r in new_deleted)),
            invalid_new_pose_retained=int(np.count_nonzero(~has_pose[921:])),
            original500_decisions_preserved=True, all_retained_prediction_fields_unchanged=True)
        for label, tolerance in (("strict", 0.), ("tolerance40ms", .04)):
            state["scoring_runs"] += 1
            save(output / "run_status.json", state)
            evaluated = scorer.evaluate(timeline, prepared_predictions[arm], tolerance)
            require(evaluated["eligible_positive_events"] == 680, "Evaluation population changed")
            save(output / arm / (label + ".json"), evaluated)
            previous_score = read(OLD / "evaluation" / arm / (label + ".json"))
            result[label] = dict(summary=training.ref.compact(evaluated),
                change_from_parent=training.ref.compare(evaluated, baseline[label]),
                change_from_original500_coverage=training.ref.compare(evaluated, previous_score),
                reused_parent_summary=training.ref.compact(baseline[label]),
                reused_original500_summary=training.ref.compact(previous_score))
        details[arm] = result
    require(all(sha(Path(path)) == digest for path, digest in context["seal"].items()),
            "Frozen inputs, model or normalization changed during evaluation")
    report = dict(completed=True, arms=details, original_pose_rows=921, new_pose_rows=263,
        original_output_coverage=500, current_output_coverage=763,
        new_valid_pose_frames=int(np.count_nonzero(has_pose[921:])), new_person_feature_shape=list(people.shape),
        all_original_OOF_probabilities_reused_exact=True, frozen_models=20, normalization_refit=False,
        input_and_source_sha256=context["seal"],
        output_sha256={p.relative_to(output).as_posix(): sha(p) for p in output.rglob("*") if p.is_file()
                       and p.name not in ("run_status.json", "console.log", "input_seal.json")},
        model_and_normalization_sha256=context["check_report"]["model_and_normalization_sha256"],
        classifier_forward_calls=state["classifier_forward_calls"], visual_model_forwards=0,
        scoring_runs=state["scoring_runs"], reused_scoring_calls=0, training_runs=0, network_calls=0,
        public15_used=False, protected33_used=False, independent_generalization=False,
        full_video_fps=None, coordinates_changed=False,
        scope="Frozen source-held-out extension on263 previously uncovered development frames; old921 OOF and original2D frame/XY preserved")
    save(output / "report.json", report)
    save(EXP / "analysis/missing_pose_evaluation_v001.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pose-output", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check and args.pose_output is None:
        parser.error("--pose-output is required for actual extension inference/evaluation")
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(),
        command=getattr(sys, "orig_argv", [sys.executable, *sys.argv]), check_only=args.check,
        completed=False, exit_code=1, classifier_forward_calls=0, visual_model_forwards=0,
        scoring_runs=0, training_runs=0, network_calls=0)
    save(args.output / "run_status.json", state)
    try:
        with (args.output / "console.log").open("x", encoding="utf-8") as stream:
            with contextlib.redirect_stdout(training.ref.Tee(sys.stdout, stream)), contextlib.redirect_stderr(training.ref.Tee(sys.stderr, stream)):
                context = frozen_inputs()
                save(args.output / "input_seal.json", context["check_report"])
                if args.check:
                    save(args.output / "check.json", context["check_report"])
                    print(json.dumps({k: v for k, v in context["check_report"].items()
                                      if not k.endswith("sha256")}), flush=True)
                else:
                    report = execute(context, args.pose_output, args.output, state)
                    print(json.dumps({arm: result["strict"]["summary"]["metrics"] for arm, result in report["arms"].items()}), flush=True)
        state.update(completed=True, exit_code=0)
    except BaseException:
        state["error"] = traceback.format_exc()
        (args.output / "stderr.log").write_text(state["error"], encoding="utf-8")
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - started)
        save(args.output / "run_status.json", state)
        (args.output / "exit_code.txt").write_text(str(state["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
