"""Replay source-held-out spatial event inference without GT, scoring or GPU."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE_ROOT = EXP / "versions/v001/participant/pingpang"
PACKAGE = PACKAGE_ROOT / "participant/spatial_event_context_v001"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
PARENT = ROOT / "experiments/20261103_robust_table_and_heads/runs/head_evaluation_v001/parent/predictions.json"
sys.path.insert(0, str(PACKAGE_ROOT))
from participant.spatial_event_context_v001.runtime import Runtime

TOLERANCE = 2e-6


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def grouped(rows, key, allowed):
    result = defaultdict(list)
    for row in rows:
        if row[key] not in allowed:
            raise ValueError("Input outside the development121 video scope")
        result[row[key]].append(row)
    return result


def candidate_identity(row):
    center = row["center_observation"]
    return (row["candidate_id"], row["native_frame"], row["native_pts_seconds"],
            center["x"], center["y"], center["conf"], tuple(row["sources"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-run", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report file")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    status = read(args.training_run / "run_status.json")
    if not status["completed"] or status["exit_code"] != 0:
        raise ValueError("Completed training and saved predictions are required")
    seal = read(args.training_run / "source_seal.json")
    if sha(args.dataset / "manifest.json") != seal["dataset_manifest_sha256"]:
        raise ValueError("Dataset differs from the completed training input")
    protocol_path = EXP / "protocol.json"
    protocol_key = protocol_path.relative_to(ROOT).as_posix()
    if sha(protocol_path) != seal["sources_sha256"][protocol_key]:
        raise ValueError("Protocol differs from the training run")
    cfg = read(args.training_run / "effective_configuration.json")
    report = read(args.training_run / "report.json")
    if sha(args.training_run / "effective_configuration.json") != report["configuration_sha256"]:
        raise ValueError("Effective configuration changed")
    for row in read(EXP / "analysis/runtime_parent_manifest.json")["files"]:
        if sha(EXP / row["path"]) != row["sha256"]:
            raise ValueError("Copied inference dependency changed")
    torch.set_num_threads(cfg["training"]["torch_threads"])
    torch.set_num_interop_threads(cfg["training"]["torch_interop_threads"])
    torch.use_deterministic_algorithms(True)

    allowed = set(read(ROOT / "experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
    videos = {v["clip_id"]: v for v in read(RESERVOIR / "videos.json")["clips"]}
    if len(allowed) != 121 or set(videos) != allowed:
        raise ValueError("Native metadata must cover the complete development121")
    observations = grouped(lines(RESERVOIR / "observations.jsonl"), "video_id", allowed)
    originals = grouped(lines(RESERVOIR / "candidates.jsonl"), "video_id", allowed)
    parent = grouped(read(PARENT), "clip_id", allowed)
    manifest = read(args.dataset / "manifest.json")
    for name in ("index.jsonl", "folds.json"):
        if sha(args.dataset / name) != manifest["output_sha256"][name]:
            raise ValueError("Prepared dataset member changed")
    for p in (RESERVOIR / "videos.json", RESERVOIR / "observations.jsonl", RESERVOIR / "candidates.jsonl", PARENT):
        if sha(p) != manifest["input_sha256"][p.relative_to(ROOT).as_posix()]:
            raise ValueError("Native inference input changed")
    for name, digest in manifest["evidence_sha256"].items():
        if sha(args.evidence_root / name) != digest:
            raise ValueError("Spatial evidence changed after dataset creation")
    index = lines(args.dataset / "index.jsonl")
    if [r["row_index"] for r in index] != list(range(len(index))):
        raise ValueError("Dataset rows differ from saved probability order")
    by_video = grouped(index, "video_id", allowed)
    oof = np.load(args.training_run / "oof_probabilities.npy", allow_pickle=False)
    if oof.shape != (len(index), 3) or not np.isfinite(oof).all():
        raise ValueError("Saved OOF probabilities have invalid shape or values")
    final_path = args.training_run / "evaluation/full_spatial/predictions.json"
    final = grouped(read(final_path), "clip_id", allowed)
    folds = read(args.dataset / "folds.json")["folds"]
    processed, receipts, video_results = set(), [], []
    for expected_fold in folds:
        fold_dir = args.training_run / "folds" / f"{expected_fold['fold_id']:02d}"
        fold = read(fold_dir / "membership.json")["fold"]
        if fold != expected_fold:
            raise ValueError("Saved model fold differs from dataset fold")
        held_out, trained = set(fold["held_out_video_ids"]), set(fold["train_video_ids"])
        if held_out & trained or held_out | trained != allowed or held_out & processed:
            raise ValueError("Saved folds do not form disjoint held-out-source inference")
        weights, statistics = fold_dir / "model.pt", fold_dir / "normalization.json"
        fit = read(fold_dir / "fit_result.json")
        weights_sha, statistics_sha = sha(weights), sha(statistics)
        if weights_sha != fit["model_sha256"] or statistics_sha != fit["normalization_sha256"]:
            raise ValueError("Saved model or normalization changed")
        load_start = time.perf_counter()
        runtime = Runtime(weights, statistics,
                          minimum_separation_seconds=cfg["selection"]["minimum_separation_seconds"])
        receipts.append(dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
                             weights_sha256=weights_sha, normalization_sha256=statistics_sha,
                             load_seconds=time.perf_counter()-load_start))
        for vid in sorted(held_out):
            evidence = read(args.evidence_root / "videos" / vid / "evidence.json")
            emitted = {p["native_frame_id"] for p in parent[vid]}
            tick = time.perf_counter()
            result = runtime.predict(videos[vid], observations[vid], originals[vid], evidence, emitted)
            elapsed = time.perf_counter()-tick
            expected = by_video[vid]
            pool_exact = ([candidate_identity(r) for r in result["candidates"]] ==
                          [candidate_identity(r) for r in expected])
            probabilities = result["probabilities"]
            expected_probabilities = oof[[r["row_index"] for r in expected]]
            shape_exact = probabilities.shape == expected_probabilities.shape
            finite = bool(np.isfinite(probabilities).all())
            max_difference = (float(np.max(np.abs(probabilities-expected_probabilities)))
                              if pool_exact and shape_exact and finite and len(expected)
                              else 0.0 if pool_exact and shape_exact and finite else None)
            selection_exact = ([(p["candidate_id"], p["frame_id"], p["pts_seconds"], p["x"], p["y"]) for p in result["events"]] ==
                               [(p["candidate_id"], p["native_frame_id"], p["pts_seconds"], p["x"], p["y"]) for p in final[vid]])
            video_results.append(dict(video_id=vid, fold_id=fold["fold_id"],
                candidate_count=len(result["candidates"]), expected_candidate_count=len(expected),
                candidate_identity_frame_pts_xy_sources_exact=pool_exact,
                probability_shape_exact=shape_exact, probabilities_finite=finite,
                maximum_probability_difference=max_difference,
                probabilities_within_tolerance=max_difference is not None and max_difference <= TOLERANCE,
                selected_count=len(result["events"]), expected_selected_count=len(final[vid]),
                selected_id_frame_pts_xy_exact=selection_exact, runtime_seconds=elapsed))
            processed.add(vid)
    complete = processed == allowed and len(folds) == 10
    zero_ids = sorted(v["video_id"] for v in video_results if v["candidate_count"] == 0)
    zero_exact = zero_ids == sorted(v for v in allowed if not by_video[v])
    passed = complete and zero_exact and all(v["candidate_identity_frame_pts_xy_sources_exact"] and
        v["probabilities_within_tolerance"] and v["selected_id_frame_pts_xy_exact"] for v in video_results)
    differences = [v["maximum_probability_difference"] for v in video_results if v["maximum_probability_difference"] is not None]
    report = dict(completed_utc=datetime.now(timezone.utc).isoformat(), passed=passed,
        scope="Cached native observations and spatial evidence through candidates/features/model/selection; no GT/scoring; not full video inference FPS",
        training_run=str(args.training_run.resolve()), dataset=str(args.dataset.resolve()),
        evidence_root=str(args.evidence_root.resolve()), probability_absolute_tolerance=TOLERANCE,
        expected_videos=len(allowed), processed_videos=len(processed), all121_processed_once=complete,
        zero_candidate_video_ids=zero_ids, zero_candidate_membership_exact=zero_exact,
        maximum_probability_difference=max(differences, default=0.0),
        all_selected_id_frame_pts_xy_exact=all(v["selected_id_frame_pts_xy_exact"] for v in video_results),
        total_runtime_seconds=sum(v["runtime_seconds"] for v in video_results),
        wall_seconds=time.perf_counter()-started, torch_version=torch.__version__,
        sources_sha256={p.relative_to(ROOT).as_posix(): sha(p)
                        for p in [Path(__file__), protocol_path, *sorted(PACKAGE.glob("*.py"))]},
        inputs_sha256={str(p.resolve()): sha(p) for p in [args.dataset / "manifest.json",
            args.dataset / "index.jsonl", args.dataset / "folds.json", args.training_run / "oof_probabilities.npy",
            final_path, RESERVOIR / "videos.json", RESERVOIR / "observations.jsonl", RESERVOIR / "candidates.jsonl", PARENT]},
        folds=receipts, videos=video_results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("passed", "processed_videos", "maximum_probability_difference",
          "all_selected_id_frame_pts_xy_exact", "total_runtime_seconds")}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
