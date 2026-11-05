"""One full121 deployment fit; reuse sealed dense losses without held-out evaluation."""
import argparse
from collections import defaultdict
import contextlib
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DATASET = EXP / "runs/dataset_v001"
TRAINER = EXP / "code/train_dense_context.py"
PROTOCOL = EXP / "deployment_protocol_v001.json"
PLAN = EXP / "analysis/deployment_training_plan_v001.json"
SEAL = EXP / "analysis/deployment_source_seal_v001.json"
spec = importlib.util.spec_from_file_location("sealed_dense_training", TRAINER)
trainer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(trainer)
read, save, sha = trainer.read, trainer.save, trainer.sha


def configuration():
    cfg, deployment = trainer.configuration(), read(PROTOCOL)
    full = deployment["full_fit"]
    assert full["fits"] == 1
    for name in ("epochs", "seed", "optimizer", "learning_rate", "weight_decay", "event_batch_size", "threads", "interop_threads"):
        assert full[name] == cfg["training"][name]
    assert full["loss"] == "Exact frozen training event_loss_terms/batch_losses"
    return cfg, deployment


def membership(index, supervision, allowed):
    bags, background = supervision["bags"], supervision["background_indices"]
    legal = sorted({i for bag in bags for i in bag["indices"]} | set(background))
    assert len(index) == 17028 and len(bags) == 1152 and len(background) == 13571 and len(legal) == 16524
    assert len(allowed) == 121 and not set(legal) & set(supervision["excluded_indices"])
    assert all(index[i]["video_id"] in allowed for i in legal)
    return dict(training_video_ids=sorted(allowed), training_candidate_rows=list(range(len(index))),
        training_event_bag_indices=list(range(len(bags))), training_background_indices=background,
        normalization_rows=legal, normalization_membership_sha256=trainer.member_sha(legal))


def prepare_plan():
    cfg, deployment = configuration()
    manifest, index, windows, supervision, _, allowed = trainer.load_dataset(DATASET)
    members = membership(index, supervision, allowed)
    source_paths = [Path(__file__).resolve(), TRAINER, PROTOCOL, trainer.PROTOCOL, trainer.ALLOWED,
        trainer.RUNTIME / "participant/dense_context_v001/model.py",
        trainer.RUNTIME / "participant/event_decision_v001/normalization.py",
        trainer.RUNTIME / "participant/event_decision_v001/trajectory_features.py"]
    old_plan = read(EXP / "analysis/training_plan_v001.json")
    for path in source_paths[1:]:
        name = path.relative_to(ROOT).as_posix()
        if name in old_plan["source_sha256"]:
            assert sha(path) == old_plan["source_sha256"][name], "Frozen research source changed: " + name
    functions = {name: hashlib.sha256(inspect.getsource(getattr(trainer,name)).encode("utf-8")).hexdigest()
                 for name in ("event_loss_terms", "batch_losses", "runtime_modules")}
    plan = dict(prepared=True, deployment_protocol=deployment, configuration=cfg,
        deployment_protocol_sha256=sha(PROTOCOL), research_protocol_sha256=sha(trainer.PROTOCOL),
        dataset_manifest_sha256=sha(DATASET / "manifest.json"), dataset_output_sha256=manifest["output_sha256"],
        source_sha256={path.relative_to(ROOT).as_posix():sha(path) for path in source_paths},
        reused_function_sha256=functions, training_membership=members, candidates=len(index), windows=len(windows),
        training_videos=121, training_events=len(supervision["bags"]), training_background_rows=len(supervision["background_indices"]),
        normalization_rows=len(members["normalization_rows"]), excluded_rows=len(supervision["excluded_indices"]),
        planned_fits=1, planned_epochs=80, planned_optimizer_steps=80*math.ceil(len(supervision["bags"])/64),
        checkpoint_selection="Fixed epoch80; no evaluation or model selection", training_fits=0,
        model_evaluation_runs=0, scoring_runs=0, public15_used=False, protected33_used=False, network_calls=0,
        interpretation="Full121 deployment fitting, not an additional validation fold; no fabricated held-out fields")
    if PLAN.exists() or SEAL.exists():
        raise FileExistsError("Preserve existing deployment preparation")
    save(PLAN, plan)
    save(SEAL, dict(plan_sha256=sha(PLAN), sources_sha256=plan["source_sha256"],
        dataset_manifest_sha256=plan["dataset_manifest_sha256"], dataset_output_sha256=plan["dataset_output_sha256"],
        reused_function_sha256=functions, training_fits=0, model_evaluation_runs=0, scoring_runs=0))
    print(json.dumps(dict(plan=PLAN.relative_to(ROOT).as_posix(), plan_sha256=sha(PLAN), source_seal_sha256=sha(SEAL),
        videos=121, events=1152, background=13571, legal_normalization=16524, excluded_rows=504,
        planned_fits=1, epochs=80, optimizer_steps=plan["planned_optimizer_steps"], training_fits=0), ensure_ascii=False))


def fit(sequence, summary, windows, supervision, members, cfg, out):
    import torch
    model_class, normalization, trajectory_features, _, _ = trainer.runtime_modules()
    out.mkdir(parents=True, exist_ok=False)
    bags, background, legal = supervision["bags"], supervision["background_indices"], members["normalization_rows"]
    norm = dict(sequence=normalization.fit_statistics(sequence[legal], "tcn"),
        summary=trajectory_features.fit_statistics(summary[legal]))
    x = torch.from_numpy(normalization.transform(sequence, norm["sequence"], "tcn"))
    z = torch.from_numpy(trajectory_features.transform(summary, norm["summary"]))
    save(out / "normalization.json", norm)
    save(out / "membership.json", members)
    training = cfg["training"]
    torch.manual_seed(training["seed"])
    rng = np.random.default_rng(training["seed"])
    model = model_class().cpu().train()
    assert sum(p.numel() for p in model.parameters()) == 31651
    optimizer = torch.optim.AdamW(model.parameters(), lr=training["learning_rate"], weight_decay=training["weight_decay"])
    batches, encoded = math.ceil(len(bags)/64), 0
    tick = time.perf_counter()
    with (out / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, 81):
            started = time.perf_counter()
            order = rng.permutation(len(bags))
            bg_batches = np.array_split(rng.permutation(background), batches)
            sums = defaultdict(float)
            for batch, start in enumerate(range(0, len(bags), 64)):
                selected_bags = [bags[i] for i in order[start:start+64]]
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = trainer.batch_losses(model, x, z, windows, selected_bags, bg_batches[batch].tolist())
                assert torch.isfinite(loss)
                loss.backward()
                optimizer.step()
                sums["event_mil"] += metrics["event_mil"]*metrics["events"]
                sums["other_contact"] += metrics["other_contact"]*metrics["events"]
                sums["background_ce"] += metrics["background_ce"]*metrics["background"]
                encoded += metrics["encoded_rows"]
            log.write(json.dumps(dict(epoch=epoch, event_mil=sums["event_mil"]/len(bags),
                other_contact=sums["other_contact"]/len(bags), background_ce=sums["background_ce"]/len(background),
                optimizer_steps=epoch*batches, epoch_seconds=time.perf_counter()-started))+"\n")
            log.flush()
            if epoch % 20 == 0:
                print(f"dense deployment epoch {epoch}/80, elapsed {time.perf_counter()-tick:.1f}s", flush=True)
    fit_seconds = time.perf_counter()-tick
    torch.save(dict(model_state_dict=model.state_dict(), classes=["table_contact", "racket_hit", "background"],
        architecture="DenseContextModel", seed=training["seed"], epoch=80, full_development_fit=True,
        training_videos=121, checkpoint_selection="Fixed epoch80; no evaluation"), out / "model.pt")
    result = dict(training_fits=1, epochs=80, seed=training["seed"], training_videos=121, training_events=len(bags),
        training_background_rows=len(background), normalization_rows=len(legal),
        normalization_membership_sha256=members["normalization_membership_sha256"], optimizer_steps=80*batches,
        encoded_training_rows_across_batches=encoded, fit_seconds=fit_seconds, parameters=31651,
        model_sha256=sha(out / "model.pt"), normalization_sha256=sha(out / "normalization.json"),
        membership_sha256=sha(out / "membership.json"), epochs_log_sha256=sha(out / "epochs.jsonl"),
        model_evaluation_runs=0, scoring_runs=0, full_development_fit=True)
    save(out / "fit_result.json", result)
    return result


def execute(out, weights, prepared):
    import torch
    if out.exists() or weights.exists():
        raise FileExistsError("Preserve existing deployment run/weights")
    plan = read(prepared)
    assert sha(prepared) == read(SEAL)["plan_sha256"]
    for name, digest in plan["source_sha256"].items():
        assert sha(ROOT / name) == digest, "Prepared source changed: " + name
    assert sha(DATASET / "manifest.json") == plan["dataset_manifest_sha256"]
    cfg, _ = configuration()
    _, index, windows, supervision, _, allowed = trainer.load_dataset(DATASET)
    members = membership(index, supervision, allowed)
    assert members == plan["training_membership"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    out.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, pid=os.getpid(),
        completed=False, exit_code=None, fits_completed=0, model_evaluation_runs=0, scoring_runs=0)
    save(out / "run_status.json", status)
    (out / "pid.txt").write_text(str(os.getpid())+"\n", encoding="ascii")
    save(out / "training_plan.json", plan)
    save(out / "source_seal.json", dict(read(SEAL), python=sys.version, torch_version=torch.__version__))
    tick = time.perf_counter()
    with (out / "console.log").open("x", encoding="utf-8") as log:
      with contextlib.redirect_stdout(trainer.Tee(sys.stdout,log)), contextlib.redirect_stderr(trainer.Tee(sys.stderr,log)):
        try:
            with np.load(DATASET / "features.npz", allow_pickle=False) as archive:
                sequence, summary = archive["sequence"], archive["summary"]
            receipt = fit(sequence, summary, windows, supervision, members, cfg, out / "fit")
            status["fits_completed"] = 1
            weights.mkdir(parents=True)
            for name in ("model.pt", "normalization.json"):
                shutil.copyfile(out / "fit" / name, weights / name)
                assert sha(weights / name) == sha(out / "fit" / name)
            result = dict(receipt, completed=True, exit_code=0, command=sys.argv,
                started_utc=status["started_utc"], ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-tick,
                plan_sha256=sha(prepared), source_seal_sha256=sha(out / "source_seal.json"),
                protocol_sha256=sha(PROTOCOL), dataset_manifest_sha256=sha(DATASET / "manifest.json"),
                deployment_weights={name:dict(path=(weights / name).relative_to(ROOT).as_posix(),sha256=sha(weights / name))
                    for name in ("model.pt", "normalization.json")},
                public15_used=False, protected33_used=False, network_calls=0, full_video_inference_fps=None, official_score=None)
            save(out / "report.json", result)
            save(weights / "provenance.json", result)
            save(EXP / "analysis/deployment_fit_v001.json", result)
            status.update(completed=True, exit_code=0)
            print(json.dumps(result, ensure_ascii=False), flush=True)
        except BaseException:
            status.update(exit_code=1, error=traceback.format_exc())
            traceback.print_exc()
            raise
        finally:
            status.update(ended_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-tick)
            save(out / "run_status.json", status)
            (out / "exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare-plan", action="store_true")
    modes.add_argument("--execute", action="store_true")
    parser.add_argument("--prepared-plan", type=Path, default=PLAN)
    parser.add_argument("--output", type=Path, default=EXP / "runs/deployment_fit_v001")
    parser.add_argument("--weights", type=Path, default=EXP / "weights/dense_context_v001")
    args = parser.parse_args()
    prepare_plan() if args.prepare_plan else execute(args.output, args.weights, args.prepared_plan)
