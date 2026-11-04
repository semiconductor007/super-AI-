"""Evaluate one fixed equal-probability event ensemble on source-held-out rows."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SPATIAL = ROOT / "experiments/20261104_spatial_event_context"
TRAJECTORY = ROOT / "experiments/20261104_event_decision_rebuild"
DATA = SPATIAL / "runs/dataset_v001"
OLD_DATA = TRAJECTORY / "runs/dataset_v002"
SPATIAL_RUN = SPATIAL / "runs/lofo_v001"
TRAJECTORY_RUN = TRAJECTORY / "runs/lofo_v001"
PACKAGE_ROOT = EXP / "versions/v001/participant/pingpang"
POLICY = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
TIMELINE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
P1 = ROOT / "experiments/20261103_robust_table_and_heads/runs/head_evaluation_v001/parent"
TOLERANCE = 2e-6
NEW_ARMS = {"trajectory_expanded_pool": "trajectory", "spatial_expanded_pool": "spatial",
            "equal_probability_fusion": "fusion"}
CONTROLS = {"parent": P1, "previous_trajectory_pool": TRAJECTORY_RUN / "evaluation/full_pool",
            "previous_spatial_pool": SPATIAL_RUN / "evaluation/full_spatial"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def key(path):
    return path.relative_to(ROOT).as_posix()


def verified_dataset(path):
    manifest = read(path / "manifest.json")
    for name, digest in manifest["output_sha256"].items():
        if sha(path / name) != digest:
            raise ValueError("Prepared dataset member differs: " + str(path / name))
    index = lines(path / "index.jsonl")
    if ([r["row_index"] for r in index] != list(range(len(index))) or
            len({r["candidate_id"] for r in index}) != len(index)):
        raise ValueError("Candidate index order/identity differs")
    return manifest, index


def fold_catalog(run, allowed):
    status = read(run / "run_status.json")
    if not status["completed"] or status["exit_code"] != 0 or status["fits_completed"] != 10:
        raise ValueError("Expected a completed ten-source expert fit")
    catalog, seen = {}, Counter()
    for folder in sorted((run / "folds").iterdir()):
        if not folder.is_dir():
            continue
        receipt = read(folder / "fit_result.json")
        for name, digest in (("model.pt", receipt["model_sha256"]),
                             ("normalization.json", receipt["normalization_sha256"]),
                             ("membership.json", receipt["membership_sha256"])):
            if sha(folder / name) != digest:
                raise ValueError("Frozen expert asset differs: " + str(folder / name))
        membership = read(folder / "membership.json")["fold"]
        train, held = set(membership["train_video_ids"]), set(membership["held_out_video_ids"])
        family = membership["held_out_family"]
        if (train & held or train | held != allowed or family in catalog or
                receipt["held_out_family"] != family or receipt["epochs"] != 80):
            raise ValueError("Expert training/held-out family identities differ")
        seen.update(held)
        catalog[family] = dict(folder=folder, fold=membership, receipt=receipt)
    if len(catalog) != 10 or set(seen) != allowed or any(n != 1 for n in seen.values()):
        raise ValueError("Expert does not predict each authorized video once out of source")
    return catalog


def prepare_inputs():
    allowed = set(read(POLICY)["video_ids"])
    current_manifest, index = verified_dataset(DATA)
    _, previous_index = verified_dataset(OLD_DATA)
    if len(allowed) != 121 or len(index) != 9046 or len(previous_index) != 8466:
        raise ValueError("Fixed development/candidate counts differ")
    if not {r["video_id"] for r in index} <= allowed or not {r["video_id"] for r in previous_index} <= allowed:
        raise ValueError("Candidate outside development121")
    current_by_id = {r["candidate_id"]: r for r in index}
    old_current_rows = []
    for old in previous_index:
        current = current_by_id[old["candidate_id"]]
        if any(old[k] != current[k] for k in ("video_id", "native_frame", "native_pts_seconds",
                                             "center_observation", "width", "height", "camera_family")):
            raise ValueError("Original candidate native identity changed")
        old_current_rows.append(current["row_index"])
    with np.load(DATA / "features.npz", allow_pickle=False) as z:
        arrays = {name: z[name] for name in ("sequence", "summary", "context", "context_masks")}
    with np.load(OLD_DATA / "features.npz", allow_pickle=False) as z:
        if not all(np.array_equal(arrays[name][old_current_rows], z[name]) for name in ("sequence", "summary")):
            raise ValueError("Shared original8466 trajectory feature values differ")
    expected_shapes = {"sequence": (9046, 15, 23), "summary": (9046, 44),
                       "context": (9046, 28), "context_masks": (9046, 28)}
    for name, shape in expected_shapes.items():
        if arrays[name].shape != shape or not np.isfinite(arrays[name]).all():
            raise ValueError("Invalid current feature shape/value: " + name)
    catalogs = {name: fold_catalog(run, allowed) for name, run in
                (("trajectory", TRAJECTORY_RUN), ("spatial", SPATIAL_RUN))}
    folds = read(DATA / "folds.json")["folds"]
    for fold in folds:
        family = fold["held_out_family"]
        for catalog in catalogs.values():
            actual = catalog[family]["fold"]
            if any(set(actual[k]) != set(fold[k]) for k in ("train_video_ids", "held_out_video_ids")):
                raise ValueError("Models must share actual train/held-out membership, not just fold number")
        held_rows = [i for i, r in enumerate(index) if r["video_id"] in set(fold["held_out_video_ids"])]
        if held_rows != fold["held_out_rows"] or any(index[i]["camera_family"] != family for i in held_rows):
            raise ValueError("Current held-out row/family assignment differs")
    return allowed, current_manifest, index, arrays, catalogs, folds, old_current_rows


def compact(result):
    families = result["per_camera_family"]
    return dict(metrics=result["metrics_on_evaluable_regions"], total_predictions=result["total_predictions"],
                excluded=result["unknown_excluded_predictions"] + result["partial_positive_excluded_predictions"],
                source_macro_f1=sum(r["f1"] for r in families) / len(families), families=families)


def evaluate(output, index, probabilities, allowed):
    from participant.event_decision_v001.selection import select_events
    spec = importlib.util.spec_from_file_location("fusion_timeline_scorer", SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    timeline = read(TIMELINE)
    if {v["clip_id"] for v in timeline["clips"]} != allowed:
        raise ValueError("Scoring timeline must contain all authorized121 videos")
    by_video = defaultdict(list)
    for row in index:
        by_video[row["video_id"]].append(row)
    predictions = {name: read(path / "predictions.json") for name, path in CONTROLS.items()}
    started = time.perf_counter()
    for arm, score_key in NEW_ARMS.items():
        rows = []
        for vid in sorted(allowed):
            candidates = by_video[vid]
            selected = select_events(candidates, probabilities[score_key][[r["row_index"] for r in candidates]],
                                     minimum_separation_seconds=.08)
            rows.extend(dict(clip_id=vid, native_frame_id=p["frame_id"], **{k: p[k] for k in
                ("x", "y", "pts_seconds", "candidate_id", "probabilities", "sources")}) for p in selected)
        predictions[arm] = rows
    selection_seconds = time.perf_counter() - started
    reports, strict = {}, {}
    for arm, rows in predictions.items():
        save(output / arm / "predictions.json", rows)
        reports[arm] = {}
        for name, tolerance in (("strict", 0.), ("tolerance40ms", .04)):
            result = scorer.evaluate(timeline, rows, tolerance)
            save(output / arm / (name + ".json"), result)
            reports[arm][name] = compact(result)
            if name == "strict":
                strict[arm] = result
    for name, path in CONTROLS.items():
        frozen = read(path / "strict.json")
        if (strict[name]["metrics_on_evaluable_regions"] != frozen["metrics_on_evaluable_regions"] or
                strict[name]["matching"] != frozen["matching"]):
            raise ValueError("Frozen control score/matching changed: " + name)
    def event_identity(rows):
        return [(p["candidate_id"], p["native_frame_id"], p["pts_seconds"], p["x"], p["y"]) for p in rows]
    if event_identity(predictions["spatial_expanded_pool"]) != event_identity(predictions["previous_spatial_pool"]):
        raise ValueError("Replayed spatial model changed final selected native events")
    base_missed = set(strict["previous_spatial_pool"]["missed_event_ids"])
    changes = {}
    for arm in NEW_ARMS:
        missed = set(strict[arm]["missed_event_ids"])
        changes[arm] = dict(recovered_event_ids=sorted(base_missed - missed),
                           lost_event_ids=sorted(missed - base_missed))
    save(output / "matched_event_changes.json", changes)
    prior = read(SPATIAL_RUN / "evaluation/matched_event_changes.json")["full_spatial"]
    fusion_missed = set(strict["equal_probability_fusion"]["missed_event_ids"])
    intersections = dict(prior_lost39_recovered=sorted(set(prior["lost_event_ids"]) - fusion_missed),
        prior_lost39_still_missed=sorted(set(prior["lost_event_ids"]) & fusion_missed),
        prior_recovered53_retained=sorted(set(prior["recovered_event_ids"]) - fusion_missed),
        prior_recovered53_lost=sorted(set(prior["recovered_event_ids"]) & fusion_missed))
    save(output / "prior_event_intersections.json", intersections)
    wins = {k: v[:, 0] > v[:, 1:].max(axis=1) for k, v in probabilities.items()}
    new_win = wins["fusion"] & ~wins["trajectory"] & ~wins["spatial"]
    different_rejections = probabilities["trajectory"][:, 1:].argmax(axis=1) != probabilities["spatial"][:, 1:].argmax(axis=1)
    selected_fusion = {p["candidate_id"] for p in predictions["equal_probability_fusion"]}
    emergent = [dict(candidate_id=r["candidate_id"], video_id=r["video_id"], native_frame=r["native_frame"],
        trajectory_probabilities=probabilities["trajectory"][i].tolist(),
        spatial_probabilities=probabilities["spatial"][i].tolist(),
        fusion_probabilities=probabilities["fusion"][i].tolist(),
        individual_non_table_winners_differ=bool(different_rejections[i]),
        finally_selected=r["candidate_id"] in selected_fusion)
        for i, r in enumerate(index) if new_win[i]]
    save(output / "fusion_wins_without_individual_table_win.json", emergent)
    base_families = {r["camera_family"]: r for r in reports["previous_spatial_pool"]["strict"]["families"]}
    family_changes = [dict(camera_family=r["camera_family"], delta_tp=r["tp"]-base_families[r["camera_family"]]["tp"],
        delta_fp=r["fp"]-base_families[r["camera_family"]]["fp"],
        delta_f1_pp=100*(r["f1"]-base_families[r["camera_family"]]["f1"]))
        for r in reports["equal_probability_fusion"]["strict"]["families"]]
    return dict(arms=reports, matched_event_changes={a: {k: len(v) for k, v in d.items()} for a, d in changes.items()},
        prior_event_intersections={k: len(v) for k, v in intersections.items()}, source_changes_vs_spatial=family_changes,
        source_up=sum(r["delta_f1_pp"] > 0 for r in family_changes), source_down=sum(r["delta_f1_pp"] < 0 for r in family_changes),
        source_unchanged=sum(r["delta_f1_pp"] == 0 for r in family_changes),
        fusion_wins_without_individual_table_win=dict(candidates=len(emergent),
            selected=sum(r["finally_selected"] for r in emergent),
            different_non_table_winners=sum(r["individual_non_table_winners_differ"] for r in emergent)),
        selection_seconds_three_arms=selection_seconds, frozen_controls_metric_and_matching_exact=True,
        spatial_native_event_replay_exact=True, evaluator_sha256=sha(SCORER), timeline_sha256=sha(TIMELINE),
        scoring_runs=len(predictions)*2, official_score=None, independent_generalization=False,
        scope="Complete121 source-declared time evaluation; no official coordinate scoring or new independent test")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), argv=sys.argv,
                  completed=False, exit_code=1, folds_completed=0, new_fit_runs=0)
    save(out / "run_status.json", status)
    (out / "pid.txt").write_text(str(os.getpid()) + "\n", encoding="ascii")
    try:
        import torch
        sys.path.insert(0, str(PACKAGE_ROOT))
        from participant.event_expert_fusion_v001.runtime import Runtime
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        protocol = read(EXP / "protocol.json")
        if protocol["fusion"]["weights"] != [.5, .5] or protocol["experts"]["fit_runs"] != 0:
            raise ValueError("Fixed no-fit equal-probability protocol differs")
        allowed, manifest, index, arrays, catalogs, folds, original_rows = prepare_inputs()
        shutil.copyfile(DATA / "index.jsonl", out / "index.jsonl")
        source = [Path(__file__), EXP / "protocol.json", SCORER,
                  *sorted((PACKAGE_ROOT / "participant").rglob("*.py"))]
        inputs = [DATA / n for n in ("manifest.json", "features.npz", "index.jsonl", "folds.json")]
        inputs += [OLD_DATA / n for n in ("manifest.json", "features.npz", "index.jsonl")]
        inputs += [POLICY, TIMELINE, TRAJECTORY_RUN / "oof_probabilities.npy", SPATIAL_RUN / "oof_probabilities.npy"]
        inputs += [p / name for p in CONTROLS.values() for name in ("predictions.json", "strict.json")]
        save(out / "source_seal.json", dict(sources_sha256={key(p): sha(p) for p in source},
            inputs_sha256={key(p): sha(p) for p in inputs}, python=sys.version, torch_version=torch.__version__,
            dataset_manifest_sha256=sha(DATA / "manifest.json"), protocol_sha256=sha(EXP / "protocol.json")))
        scores = {name: np.full((len(index), 3), np.nan, dtype=np.float32) for name in ("trajectory", "spatial", "fusion")}
        seen = np.zeros(len(index), dtype=np.int32)
        paired = []
        for fold in folds:
            family = fold["held_out_family"]
            old, spatial = (catalogs[k][family] for k in ("trajectory", "spatial"))
            t0 = time.perf_counter()
            runtime = Runtime(trajectory_weights=old["folder"] / "model.pt",
                trajectory_statistics=old["folder"] / "normalization.json",
                spatial_weights=spatial["folder"] / "model.pt",
                spatial_statistics=spatial["folder"] / "normalization.json")
            loaded = time.perf_counter()
            held = np.asarray(fold["held_out_rows"], dtype=np.int64)
            p = runtime.probabilities(*(arrays[k][held] for k in ("sequence", "summary", "context", "context_masks")))
            ended = time.perf_counter()
            for name in scores:
                if p[name].shape != (len(held), 3) or not np.isfinite(p[name]).all():
                    raise ValueError("Invalid expert/fusion probabilities")
                scores[name][held] = p[name]
            seen[held] += 1
            paired.append(dict(fold_id=fold["fold_id"], held_out_family=family,
                train_video_ids=fold["train_video_ids"], held_out_video_ids=fold["held_out_video_ids"],
                held_out_rows=fold["held_out_rows"], load_seconds=loaded-t0, model_and_fusion_seconds=ended-loaded,
                trajectory=dict(folder=key(old["folder"]), **old["receipt"]),
                spatial=dict(folder=key(spatial["folder"]), **spatial["receipt"])))
            status["folds_completed"] += 1
            save(out / "run_status.json", status)
            print(f"held-out {family}: {len(held)} rows, {ended-t0:.3f}s", flush=True)
        if not np.all(seen == 1):
            raise ValueError("Each candidate must have exactly one held-out-source prediction")
        old_prob = np.load(TRAJECTORY_RUN / "oof_probabilities.npy", allow_pickle=False)
        spatial_prob = np.load(SPATIAL_RUN / "oof_probabilities.npy", allow_pickle=False)
        if old_prob.shape != (8466, 3) or spatial_prob.shape != (9046, 3):
            raise ValueError("Original OOF shape differs")
        old_difference = float(np.max(np.abs(scores["trajectory"][original_rows] - old_prob)))
        spatial_difference = float(np.max(np.abs(scores["spatial"] - spatial_prob)))
        if max(old_difference, spatial_difference) > TOLERANCE:
            raise ValueError("Frozen model replay exceeds probability tolerance")
        for name, values in scores.items():
            np.save(out / (name + "_probabilities.npy"), values)
        save(out / "folds.json", dict(folds=paired))
        result = evaluate(out / "evaluation", index, scores, allowed)
        report = dict(schema="event_expert_fusion_comparison.v1", protocol_sha256=sha(EXP / "protocol.json"),
            dataset_manifest_sha256=sha(DATA / "manifest.json"), candidate_rows=len(index), videos=121,
            pure2d_original_feature_identity_exact=True, original8466_trajectory_probability_max_difference=old_difference,
            spatial9046_probability_max_difference=spatial_difference, probability_absolute_tolerance=TOLERANCE,
            held_out_source_pairing_exact=True, all_candidate_rows_predicted_once=True, new_fit_runs=0,
            expert_model_loads=20, model_and_fusion_seconds=sum(p["model_and_fusion_seconds"] for p in paired),
            model_load_seconds=sum(p["load_seconds"] for p in paired), folds=paired,
            cost_scope="Cached already-built features through two model forwards and probability averaging; excludes feature construction/perception, not full inference FPS",
            evaluation=result, full_video_inference_fps=None, protected33_used=False, public15_used=False)
        save(out / "report.json", report)
        status.update(completed=True, exit_code=0)
        print(json.dumps({a: r["strict"]["metrics"] for a, r in result["arms"].items()}), flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        print(status["error"], flush=True)
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(out / "run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
