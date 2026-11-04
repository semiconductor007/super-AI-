"""Ten source-held-out fits of the joint interval-trained event-decision block."""
from __future__ import annotations
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUNTIME = EXP / "versions/v001/participant/pingpang"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
PREVIOUS = ROOT / "experiments/20261103_robust_table_and_heads/runs/head_evaluation_v001"
TRAJECTORY = ROOT / "experiments/20261104_trajectory_mlp/runs/lofo_v001"
sys.path.insert(0, str(RUNTIME))
from participant.event_decision_v001 import normalization, trajectory_features
from participant.event_decision_v001.selection import select_events


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def compact(result):
    families = result["per_camera_family"]
    return dict(metrics=result["metrics_on_evaluable_regions"], total_predictions=result["total_predictions"],
                excluded=result["unknown_excluded_predictions"] + result["partial_positive_excluded_predictions"],
                source_macro_f1=sum(f["f1"] for f in families) / len(families), families=families)


def fit_fold(sequence, summary, supervision, fold, cfg, path):
    import torch
    from participant.event_decision_v001.model import EventDecisionModel, event_interval_nll
    path.mkdir(parents=True)
    bags = [supervision["bags"][i] for i in fold["train_bag_indices"]]
    bg = np.asarray(fold["train_background_indices"], dtype=np.int64)
    legal = np.asarray(sorted({i for b in bags for i in b["indices"]} | set(bg.tolist())), dtype=np.int64)
    held = np.asarray(fold["held_out_rows"], dtype=np.int64)
    assert len(bags) and len(bg) and not set(legal) & set(held) and set(legal) <= set(fold["train_rows"])
    norm = dict(sequence=normalization.fit_statistics(sequence[legal], "tcn"),
                summary=trajectory_features.fit_statistics(summary[legal]))
    # Normalize using this fold's training statistics only; held-out values never fit a statistic.
    x = torch.from_numpy(normalization.transform(sequence, norm["sequence"], "tcn"))
    z = torch.from_numpy(trajectory_features.transform(summary, norm["summary"]))
    torch.manual_seed(cfg["training"]["seed"])
    rng = np.random.default_rng(cfg["training"]["seed"])
    model = EventDecisionModel().cpu().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["learning_rate"],
                                 weight_decay=cfg["optimizer"]["weight_decay"])
    batch_size = cfg["training"]["event_batch_size"]
    batches = math.ceil(len(bags) / batch_size)
    started = time.perf_counter()
    with (path / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, cfg["training"]["epochs"] + 1):
            event_order = rng.permutation(len(bags))
            background_batches = np.array_split(rng.permutation(bg), batches)
            event_sum = background_sum = 0.0
            for batch, start in enumerate(range(0, len(bags), batch_size)):
                event_batch = [bags[i] for i in event_order[start:start + batch_size]]
                negative_rows = background_batches[batch].tolist()
                selected = [i for b in event_batch for i in b["indices"]] + negative_rows
                assert len(selected) == len(set(selected))
                local = {i: j for j, i in enumerate(selected)}
                optimizer.zero_grad(set_to_none=True)
                logp = torch.log_softmax(model(x[selected], z[selected]), dim=-1)
                event_losses = [event_interval_nll(logp, [local[i] for i in b["indices"]], b["class_id"]) for b in event_batch]
                event_loss = torch.stack(event_losses).mean()
                background_loss = -logp[[local[i] for i in negative_rows], 2].mean() if negative_rows else logp.sum() * 0
                loss = .5 * (event_loss + background_loss)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite event loss")
                loss.backward()
                optimizer.step()
                event_sum += float(event_loss.detach()) * len(event_batch)
                background_sum += float(background_loss.detach()) * len(negative_rows)
            log.write(json.dumps(dict(epoch=epoch, event_nll=event_sum / len(bags),
                                      background_ce=background_sum / len(bg))) + "\n")
            log.flush()
            if epoch % 20 == 0:
                print(f"fold {fold['fold_id']} epoch {epoch}/{cfg['training']['epochs']}, elapsed {time.perf_counter()-started:.1f}s", flush=True)
    model.eval()
    scores = []
    infer_start = time.perf_counter()
    with torch.inference_mode():
        for chunk in np.array_split(held, max(1, math.ceil(len(held) / 512))):
            scores.append(torch.softmax(model(x[chunk], z[chunk]), -1).numpy())
    scores = np.concatenate(scores)
    inference_seconds = time.perf_counter() - infer_start
    torch.save({"model_state_dict": model.state_dict(), "seed": cfg["training"]["seed"],
                "epoch": epoch, "classes": ["table_contact", "racket_hit", "background"]}, path / "model.pt")
    save(path / "normalization.json", norm)
    save(path / "membership.json", dict(fold=fold, normalization_rows=legal.tolist()))
    receipt = dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
                   training_events=len(bags), training_background_rows=len(bg), normalization_rows=len(legal),
                   held_out_rows=len(held), epochs=epoch, optimizer_steps=epoch*batches,
                   fit_seconds=infer_start-started, held_out_model_seconds=inference_seconds,
                   model_sha256=sha(path / "model.pt"), normalization_sha256=sha(path / "normalization.json"),
                   membership_sha256=sha(path / "membership.json"), parameters=sum(p.numel() for p in model.parameters()))
    save(path / "fit_result.json", receipt)
    return held, scores, receipt


def evaluate(dataset, output, index, scores, cfg):
    spec = importlib.util.spec_from_file_location("event_timeline_evaluator", SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    timeline = read(RESERVOIR / "training/timeline.json")
    allowed = set(read(ROOT / "experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
    assert {v["clip_id"] for v in timeline["clips"]} == allowed
    assert {r["video_id"] for r in index} <= allowed  # Zero-proposal videos stay in the full timeline evaluation.
    parent = read(PREVIOUS / "parent/predictions.json")
    original_joint = read(PREVIOUS / "joint/predictions.json")
    trajectory_joint = lines(TRAJECTORY / "trajectory_joint_predictions.jsonl")
    parent_keys = {(p["clip_id"], p["native_frame_id"]) for p in parent}
    by_video = defaultdict(list)
    for row in index:
        by_video[row["video_id"]].append(row)
    arms = dict(parent=parent, previous_joint=original_joint, previous_trajectory_joint=trajectory_joint)
    selection_start = time.perf_counter()
    for arm in ("full_pool", "anchors_only", "parent_outputs_only"):
        predicted = []
        for vid, all_rows in by_video.items():
            rows = [r for r in all_rows if arm == "full_pool" or
                    arm == "anchors_only" and any(s != "localization_support" for s in r["sources"]) or
                    arm == "parent_outputs_only" and (vid, r["native_frame"]) in parent_keys]
            chosen = select_events(rows, scores[[r["row_index"] for r in rows]],
                                   minimum_separation_seconds=cfg["selection"]["minimum_separation_seconds"])
            predicted.extend(dict(clip_id=vid, native_frame_id=p["frame_id"], **{k: p[k] for k in
                                 ("x", "y", "pts_seconds", "candidate_id", "probabilities", "sources")}) for p in chosen)
        arms[arm] = predicted
    selection_seconds = time.perf_counter() - selection_start
    report, details = {}, {}
    for arm, rows in arms.items():
        save(output / arm / "predictions.json", rows)
        report[arm] = {}
        for name, tolerance in (("strict", 0.0), ("tolerance40ms", .040)):
            result = scorer.evaluate(timeline, rows, tolerance)
            save(output / arm / (name + ".json"), result)
            report[arm][name] = compact(result)
            if name == "strict":
                details[arm] = result
    original = read(PREVIOUS / "parent/strict.json")
    assert details["parent"]["metrics_on_evaluable_regions"] == original["metrics_on_evaluable_regions"]
    assert details["parent"]["matching"] == original["matching"]
    changes = {}
    base_missed = set(details["previous_trajectory_joint"]["missed_event_ids"])
    for arm in ("full_pool", "anchors_only", "parent_outputs_only"):
        missed = set(details[arm]["missed_event_ids"])
        changes[arm] = dict(recovered_event_ids=sorted(base_missed-missed), lost_event_ids=sorted(missed-base_missed))
    save(output / "matched_event_changes.json", changes)
    return dict(arms=report, matched_event_changes={a: {k: len(v) for k, v in d.items()} for a, d in changes.items()},
                selection_seconds_three_arms=selection_seconds, parent_metric_and_matching_exact=True,
                evaluator_sha256=sha(SCORER), timeline_sha256=sha(RESERVOIR / "training/timeline.json"),
                full_video_inference_fps=None, official_score=None, independent_generalization=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=None, fits_completed=0)
    save(out / "run_status.json", status)
    (out / "pid.txt").write_text(str(os.getpid()), encoding="ascii")
    try:
        import torch
        from participant.event_decision_v001.model import event_interval_nll
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        # Check the probabilistic identity, not a test mirroring its implementation.
        p = torch.tensor([[.8, .1, .1], [.2, .1, .7]], dtype=torch.float64)
        assert abs(float(event_interval_nll(p.log(), [0, 1], 0)) + math.log(.8*.7 + .1*.2)) < 1e-12
        cfg = read(EXP / "protocol.json")
        manifest = read(args.dataset / "manifest.json")
        for name, digest in manifest["output_sha256"].items():
            assert sha(args.dataset / name) == digest, "Prepared input changed"
        with np.load(args.dataset / "features.npz", allow_pickle=False) as archive:
            sequence, summary = archive["sequence"], archive["summary"]
        index = lines(args.dataset / "index.jsonl")
        supervision, folds = read(args.dataset / "supervision.json"), read(args.dataset / "folds.json")["folds"]
        assert len(index) == len(sequence) == len(summary) and len(folds) == 10
        for f in folds:
            assert all(index[i]["camera_family"] != f["held_out_family"] for i in f["train_rows"])
            assert all(index[i]["camera_family"] == f["held_out_family"] for i in f["held_out_rows"])
        source = [Path(__file__), EXP / "protocol.json", *sorted((RUNTIME / "participant/event_decision_v001").glob("*.py"))]
        save(out / "source_seal.json", dict(dataset_manifest_sha256=sha(args.dataset / "manifest.json"),
             sources_sha256={str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in source},
             torch_version=torch.__version__, python=sys.version))
        scores, seen = np.full((len(index), 3), np.nan, dtype=np.float32), np.zeros(len(index), dtype=np.int32)
        receipts = []
        for fold in folds:
            held, probabilities, receipt = fit_fold(sequence, summary, supervision, fold, cfg,
                                                   out / "folds" / f"{fold['fold_id']:02d}")
            scores[held] = probabilities
            seen[held] += 1
            receipts.append(receipt)
            status["fits_completed"] += 1
            save(out / "run_status.json", status)
            print(f"fold {fold['fold_id']} complete: {receipt['fit_seconds']:.1f}s", flush=True)
        assert np.all(seen == 1) and np.isfinite(scores).all()
        np.save(out / "oof_probabilities.npy", scores)
        (out / "oof_predictions.jsonl").write_text("".join(json.dumps(dict(candidate_id=r["candidate_id"],
            video_id=r["video_id"], native_frame=r["native_frame"], row_index=i, held_out_family=r["camera_family"],
            probabilities=scores[i].tolist())) + "\n" for i, r in enumerate(index)), encoding="utf-8")
        result = evaluate(args.dataset, out / "evaluation", index, scores, cfg)
        save(out / "report.json", dict(protocol_sha256=sha(EXP / "protocol.json"), dataset_manifest_sha256=sha(args.dataset / "manifest.json"),
             fits=receipts, evaluation=result, training_fits=len(receipts), final_full121_fit=False))
        status.update(completed=True, exit_code=0)
        print(json.dumps({k: v["strict"]["metrics"] for k, v in result["arms"].items()}), flush=True)
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(out / "run_status.json", status)


if __name__ == "__main__":
    main()
