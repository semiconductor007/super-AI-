"""One fixed full-development spatial-event deployment fit; no evaluation."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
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
SPATIAL = ROOT / "experiments/20261104_spatial_event_context"
PREVIOUS = ROOT / "experiments/20261104_event_decision_rebuild"
DATASET = SPATIAL / "runs/dataset_v001"
RUNTIME = EXP / "versions/v001/participant/pingpang/participant"
DEVELOPMENT = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
PROTECTED = DEVELOPMENT.with_name("protected_videos.json")
PLAN = EXP / "analysis/full_fit_plan.json"
sys.path.insert(0, str(RUNTIME))
from event_decision_v001 import normalization as sequence_normalization, trajectory_features
from spatial_event_context_v001 import normalization as context_normalization


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def relative(path):
    return path.relative_to(ROOT).as_posix()


def configuration():
    previous = read(PREVIOUS / "protocol.json")
    cfg = {key: previous[key] for key in ("training", "optimizer")}
    assert (cfg["training"]["fits"], cfg["training"]["epochs"], cfg["training"]["seed"],
            cfg["training"]["event_batch_size"]) == (10, 80, 20261103, 64)
    assert cfg["optimizer"] == dict(name="AdamW", learning_rate=.001, weight_decay=.0001)
    cfg["training"]["fits"] = 1
    cfg.update(model=dict(sequence=[15, 23], temporal_channels=32, dilations=[1, 2, 4],
        trajectory_columns=44, context_columns=28, context_masks=28, summary_input_columns=100,
        mlp_hidden=64, classes=["table_contact", "racket_hit", "background"],
        parameters=16838, logits_combination="mean", from_scratch=True),
        context_names=list(context_normalization.CONTEXT_NAMES),
        loss="0.5 * mean whole-event marginal NLL + 0.5 * mean background CE",
        normalization="Existing sequence/summary rules and masked context moments, fitted only on legal bag/background rows",
        checkpoint="Fixed epoch80; no selection, early stopping, or evaluated checkpoint",
        evaluation_runs=0, training_set_score_runs=0, held_out_split=None)
    return cfg


def prepare_inputs():
    """Verify existing metadata and membership without fitting or scoring."""
    manifest = read(DATASET / "manifest.json")
    for name, digest in manifest["output_sha256"].items():
        assert sha(DATASET / name) == digest, "Prepared dataset changed: " + name
    assert manifest["input_sha256"][relative(DEVELOPMENT)] == sha(DEVELOPMENT)
    allowed, protected = set(read(DEVELOPMENT)["video_ids"]), set(read(PROTECTED)["video_ids"])
    assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
    index = [json.loads(s) for s in (DATASET / "index.jsonl").read_text(encoding="utf-8").splitlines() if s]
    supervision = read(DATASET / "supervision.json")
    folds = read(DATASET / "folds.json")["folds"]
    assert len(folds) == 10
    assert {v for f in folds for v in f["held_out_video_ids"]} == allowed
    assert [r["row_index"] for r in index] == list(range(len(index)))
    assert {r["video_id"] for r in index} <= allowed
    bags = supervision["bags"]
    bag_rows = [i for bag in bags for i in bag["indices"]]
    bg = supervision["background_indices"]
    excluded = supervision["excluded_indices"]
    assert len(bag_rows) == len(set(bag_rows)) and len(bg) == len(set(bg))
    assert not set(bag_rows) & set(bg)
    legal = sorted(set(bag_rows) | set(bg))
    assert not set(legal) & set(excluded) and set(legal) | set(excluded) == set(range(len(index)))
    assert supervision["classes"] == dict(table_contact=0, racket_hit=1, background=2)
    for number, bag in enumerate(bags):
        assert bag["bag_index"] == number and bag["class_id"] in (0, 1) and bag["indices"]
        assert bag["video_id"] in allowed
        assert all(index[i]["video_id"] == bag["video_id"] for i in bag["indices"])
    normalization_videos = sorted({index[i]["video_id"] for i in legal})
    assert not set(normalization_videos) & protected
    counts = dict(development_videos=len(allowed), candidate_videos=len({r["video_id"] for r in index}),
        zero_candidate_video_ids=sorted(allowed - {r["video_id"] for r in index}),
        candidates=len(index), bags=len(bags), bag_kinds=dict(Counter(b["kind"] for b in bags)),
        bag_member_rows=len(bag_rows), background_rows=len(bg), normalization_rows=len(legal),
        excluded_rows=len(excluded), normalization_videos=len(normalization_videos),
        optimizer_steps=80 * math.ceil(len(bags) / 64))
    assert (counts["candidates"], counts["bags"], counts["bag_member_rows"], counts["background_rows"],
            counts["normalization_rows"], counts["excluded_rows"], counts["optimizer_steps"]) == (
            9046, 1080, 2753, 5874, 8627, 419, 1360)
    membership = dict(training_scope="Full permitted development121 deployment fit; no validation fold",
        train_video_ids=sorted(allowed), normalization_video_ids=normalization_videos,
        zero_candidate_video_ids=counts["zero_candidate_video_ids"],
        train_bag_indices=list(range(len(bags))), train_event_ids=[b["event_id"] for b in bags],
        train_background_indices=bg, normalization_rows=legal, excluded_rows=excluded,
        protected_video_overlap=[], evaluation_runs=0)
    paths = [DATASET / n for n in ("manifest.json", "features.npz", "index.jsonl", "supervision.json", "folds.json")]
    paths += [DEVELOPMENT, PROTECTED]
    sources = [Path(__file__), EXP / "protocol.json", PREVIOUS / "protocol.json", SPATIAL / "protocol.json",
        SPATIAL / "code/train_spatial_events.py",
        *[RUNTIME / "event_decision_v001" / n for n in ("normalization.py", "trajectory_features.py", "native_features.py")],
        *[RUNTIME / "spatial_event_context_v001" / n for n in ("model.py", "normalization.py", "features.py")]]
    facts = dict(dataset=relative(DATASET), counts=counts,
        input_sha256={relative(p): sha(p) for p in paths},
        source_sha256={relative(p): sha(p) for p in sources}, configuration=configuration())
    return facts, membership, supervision


def prepare_plan():
    facts, _, _ = prepare_inputs()
    assert not PLAN.exists(), "Preserve the frozen full-fit plan"
    plan = dict(schema="full121_spatial_deployment_fit.v1", created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="Fit the already selected spatial event model once for the full runtime bridge",
        selected_research_model="spatial_event_context_v001, prior ten-source OOF configuration",
        decision="Fixed equal-probability fusion did not improve the selected spatial model; no new fusion variant",
        selection_evidence=[relative(EXP / "runs/oof_v001/report.json"), relative(SPATIAL / "runs/lofo_v001/report.json")],
        preserves_oof_comparison=True, final_full121_fit=True, protected33_used=False,
        public15_used=False, evaluation_runs=0, training_set_score_runs=0,
        output_names=dict(model="model.pt", normalization="normalization.json"),
        deployment_names=dict(model="weights/event_expert_final_v001/spatial.pt",
                              normalization="weights/event_expert_final_v001/spatial_normalization.json"),
        interpretation="Deployment weights are not OOF weights; no independent accuracy is measured in this fit", **facts)
    save(PLAN, plan)
    return plan


def fit(sequence, summary, context, masks, supervision, membership, cfg, out, log):
    import torch
    from spatial_event_context_v001.model import SpatialEventModel, event_interval_nll
    bags = supervision["bags"]
    bg = np.asarray(membership["train_background_indices"], dtype=np.int64)
    legal = np.asarray(membership["normalization_rows"], dtype=np.int64)
    norm = dict(sequence=sequence_normalization.fit_statistics(sequence[legal], "tcn"),
                summary=trajectory_features.fit_statistics(summary[legal]),
                context=context_normalization.fit_statistics(context[legal], masks[legal]))
    x = torch.from_numpy(sequence_normalization.transform(sequence, norm["sequence"], "tcn"))
    z = torch.from_numpy(np.concatenate((trajectory_features.transform(summary, norm["summary"]),
        context_normalization.transform(context, masks, norm["context"])), axis=1))
    assert z.shape == (len(sequence), 100) and norm["context"]["training_rows"] == len(legal)
    save(out / "normalization.json", norm)
    save(out / "membership.json", membership)
    torch.manual_seed(cfg["training"]["seed"])
    rng = np.random.default_rng(cfg["training"]["seed"])
    model = SpatialEventModel().cpu().train()
    parameters = sum(p.numel() for p in model.parameters())
    assert parameters == cfg["model"]["parameters"]
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["optimizer"]["learning_rate"],
                                 weight_decay=cfg["optimizer"]["weight_decay"])
    batch_size = cfg["training"]["event_batch_size"]
    batches = math.ceil(len(bags) / batch_size)
    started = time.perf_counter()
    with (out / "epochs.jsonl").open("x", encoding="utf-8") as epoch_log:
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
                event_loss = torch.stack([event_interval_nll(logp, [local[i] for i in b["indices"]],
                    b["class_id"]) for b in event_batch]).mean()
                background_loss = -logp[[local[i] for i in negative_rows], 2].mean() if negative_rows else logp.sum() * 0
                loss = .5 * (event_loss + background_loss)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite spatial-event loss")
                loss.backward()
                optimizer.step()
                event_sum += float(event_loss.detach()) * len(event_batch)
                background_sum += float(background_loss.detach()) * len(negative_rows)
            epoch_log.write(json.dumps(dict(epoch=epoch, event_nll=event_sum / len(bags),
                background_ce=background_sum / len(bg), semantics="Optimization diagnostics, not evaluated accuracy")) + "\n")
            epoch_log.flush()
            if epoch % 20 == 0:
                log(f"full121 epoch {epoch}/80, elapsed {time.perf_counter()-started:.1f}s")
    fit_seconds = time.perf_counter() - started
    model.eval()
    torch.save(dict(model_state_dict=model.state_dict(), seed=cfg["training"]["seed"], epoch=epoch,
        classes=cfg["model"]["classes"], context_names=cfg["context_names"], summary_input_columns=100), out / "model.pt")
    receipt = dict(training_events=len(bags), training_background_rows=len(bg), normalization_rows=len(legal),
        permitted_training_videos=len(membership["train_video_ids"]),
        videos_with_normalization_rows=len(membership["normalization_video_ids"]),
        training_fits=1, final_full121_fit=True, epochs=epoch, seed=cfg["training"]["seed"],
        optimizer_steps=epoch*batches, fit_seconds=fit_seconds, parameters=parameters,
        evaluation_runs=0, training_set_score_runs=0, protected33_used=False,
        model_sha256=sha(out / "model.pt"), normalization_sha256=sha(out / "normalization.json"),
        membership_sha256=sha(out / "membership.json"), epoch_log_sha256=sha(out / "epochs.jsonl"))
    save(out / "fit_result.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    out, started = args.output, time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        completed=False, exit_code=1, fits_completed=0, evaluation_runs=0)
    save(out / "run_status.json", status)
    (out / "pid.txt").write_text(str(os.getpid()), encoding="ascii")

    def log(message):
        print(message, flush=True)
        with (out / "console.log").open("a", encoding="utf-8") as handle:
            handle.write(message + "\n")

    try:
        plan = read(PLAN)
        facts, membership, supervision = prepare_inputs()
        assert all(plan[k] == value for k, value in facts.items()), "Frozen fit plan differs from current inputs/code"
        cfg = plan["configuration"]
        import torch
        torch.set_num_threads(cfg["training"]["torch_threads"])
        torch.set_num_interop_threads(cfg["training"]["torch_interop_threads"])
        torch.use_deterministic_algorithms(True)
        with np.load(DATASET / "features.npz", allow_pickle=False) as archive:
            sequence, summary = archive["sequence"], archive["summary"]
            context, masks = archive["context"], archive["context_masks"]
            assert archive["context_names"].tolist() == cfg["context_names"]
        assert sequence.shape == (9046, 15, 23) and summary.shape == (9046, 44)
        assert context.shape == masks.shape == (9046, 28)
        context_normalization.validate(context, masks)
        save(out / "effective_configuration.json", cfg)
        save(out / "source_seal.json", dict(full_fit_plan_sha256=sha(PLAN), **facts,
            python=sys.version, torch_version=torch.__version__, numpy_version=np.__version__))
        log("Starting one fixed full121 spatial deployment fit; 80 epochs; no evaluation")
        receipt = fit(sequence, summary, context, masks, supervision, membership, cfg, out, log)
        status.update(completed=True, exit_code=0, fits_completed=1, fit_seconds=receipt["fit_seconds"])
        log(json.dumps(receipt, ensure_ascii=False))
    except BaseException:
        status.update(error=traceback.format_exc())
        log(status["error"])
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(out / "run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
