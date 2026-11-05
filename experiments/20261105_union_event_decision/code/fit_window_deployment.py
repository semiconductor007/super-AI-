"""One fixed full-development fit of the unchanged window event model.

The training body is copied verbatim from the sealed source-held-out trainer,
ending before held-out inference. Membership/normalization helpers are reused.
No evaluation or score-based checkpoint selection is performed here.
"""
from __future__ import annotations
import argparse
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

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261104_event_presence_location"
PARENT_TRAINER = PARENT / "code/train_window_events.py"
RUNTIME = PARENT / "versions/v001/participant/pingpang/participant"
spec = importlib.util.spec_from_file_location("fixed_window_training", PARENT_TRAINER)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
read, save, sha = parent.read, parent.save, parent.sha
fold_membership = parent.fold_membership


def fit_deployment(sequence, summary, windows, supervision, fold, cfg, path, base):
    import numpy as np
    import torch
    from event_window_v001.model import WindowEventModel
    path.mkdir(parents=True, exist_ok=False)
    membership = fold_membership(windows, supervision, fold)
    save(path / "membership.json", membership)
    legal = membership["normalization_rows"]
    norm = dict(sequence=base.normalization.fit_statistics(sequence[legal], "tcn"),
                summary=base.trajectory_features.fit_statistics(summary[legal]))
    save(path / "normalization.json", norm)
    x = torch.from_numpy(base.normalization.transform(sequence, norm["sequence"], "tcn"))
    z = torch.from_numpy(base.trajectory_features.transform(summary, norm["summary"]))
    events = [supervision["events"][i] for i in fold["train_event_indices"]]
    bg = np.asarray(fold["train_background_windows"], dtype=np.int64)
    train = cfg["training"]
    torch.manual_seed(train["seed"])
    rng = np.random.default_rng(train["seed"])
    model = WindowEventModel().cpu().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train["learning_rate"], weight_decay=train["weight_decay"])
    batch_size, batches = train["event_batch_size"], math.ceil(len(events) / train["event_batch_size"])
    encoded_rows, started = 0, time.perf_counter()
    with (path / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, train["epochs"] + 1):
            event_order = rng.permutation(len(events))
            background_batches = np.array_split(rng.permutation(bg), batches)
            event_sum = background_sum = presence_sum = location_sum = 0.0
            epoch_start = time.perf_counter()
            for batch, start in enumerate(range(0, len(events), batch_size)):
                event_batch = [events[i] for i in event_order[start:start + batch_size]]
                positive = [supervision["positive_windows"][pi] for event in event_batch for pi in event["positive_window_indices"]]
                negatives = background_batches[batch].tolist()
                active_windows = [p["window_index"] for p in positive] + negatives
                selected = sorted({i for wi in active_windows for i in windows[wi]["member_rows"]})
                encoded_rows += len(selected)
                local = {i: j for j, i in enumerate(selected)}
                members = [[local[i] for i in windows[wi]["member_rows"]] for wi in active_windows]
                optimizer.zero_grad(set_to_none=True)
                embeddings = model.encode(x[selected], z[selected])
                logp = torch.log_softmax(model.window_logits(embeddings, members), dim=-1)
                location = model.location(embeddings)
                # Batch all conditional location denominators/numerators, then
                # average windows within each physical event via index_add.
                # Python only assembles indices/masks; it creates no per-window graph.
                positive_count = len(positive)
                width = max(len(m) for m in members[:positive_count])
                padded = np.zeros((positive_count, width), dtype=np.int64)
                member_mask = np.zeros((positive_count, width), dtype=bool)
                target_mask = np.zeros((positive_count, width), dtype=bool)
                for j, p in enumerate(positive):
                    count = len(members[j])
                    padded[j, :count] = members[j]
                    member_mask[j, :count] = True
                    targets = set(p["positive_rows"])
                    target_mask[j, :count] = [i in targets for i in windows[p["window_index"]]["member_rows"]]
                kinds = torch.tensor([p["class_id"] for p in positive], dtype=torch.long)
                event_ids = torch.tensor([i for i, event in enumerate(event_batch)
                    for _ in event["positive_window_indices"]], dtype=torch.long)
                gathered = location[torch.from_numpy(padded)].gather(2,
                    kinds[:, None, None].expand(-1, width, 1)).squeeze(-1)
                loc_nll = torch.logsumexp(gathered.masked_fill(~torch.from_numpy(member_mask), -torch.inf), dim=1) - \
                    torch.logsumexp(gathered.masked_fill(~torch.from_numpy(target_mask), -torch.inf), dim=1)
                presence_ce = -logp[torch.arange(positive_count), kinds]
                event_counts = torch.bincount(event_ids, minlength=len(event_batch)).to(logp.dtype)
                presence_by_event = logp.new_zeros(len(event_batch)).index_add(0, event_ids, presence_ce) / event_counts
                location_by_event = logp.new_zeros(len(event_batch)).index_add(0, event_ids, loc_nll) / event_counts
                event_loss = (presence_by_event + location_by_event).mean()
                background_loss = -logp[len(positive):, 2].mean() if negatives else logp.sum() * 0
                loss = .5 * (event_loss + background_loss)
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite window loss")
                loss.backward()
                optimizer.step()
                event_sum += float(event_loss.detach()) * len(event_batch)
                presence_sum += float(presence_by_event.mean().detach()) * len(event_batch)
                location_sum += float(location_by_event.mean().detach()) * len(event_batch)
                background_sum += float(background_loss.detach()) * len(negatives)
            log.write(json.dumps(dict(epoch=epoch, event_loss=event_sum / len(events),
                event_presence_ce=presence_sum / len(events), event_location_interval_nll=location_sum / len(events),
                background_ce=background_sum / len(bg), epoch_seconds=time.perf_counter() - epoch_start)) + "\n")
            log.flush()
            if epoch % 20 == 0:
                print(f"fold {fold['fold_id']} epoch {epoch}/{train['epochs']}, elapsed {time.perf_counter()-started:.1f}s", flush=True)
    fit_seconds = time.perf_counter() - started
    model.eval()
    torch.save(dict(model_state_dict=model.state_dict(), seed=train["seed"], epoch=epoch,
        classes=["table_contact", "racket_hit", "background"], location_classes=["table_contact", "racket_hit"],
        architecture="WindowEventModel", full_development_fit=True, training_videos=121,
        checkpoint_selection="Fixed final epoch80; no evaluation"), path / "model.pt")
    receipt = dict(training_events=len(events),
        training_positive_windows=len(membership["training_positive_window_indices"]),
        training_background_windows=len(bg), normalization_rows=len(legal),
        normalization_membership_sha256=membership["normalization_membership_sha256"],
        epochs=epoch, optimizer_steps=epoch*batches, encoded_training_rows_across_batches=encoded_rows,
        fit_seconds=fit_seconds, model_sha256=sha(path / "model.pt"),
        normalization_sha256=sha(path / "normalization.json"), membership_sha256=sha(path / "membership.json"),
        parameters=sum(p.numel() for p in model.parameters()), training_fits=1,
        model_evaluation_runs=0, scoring_runs=0, full_development_fit=True)
    save(path / "fit_result.json", receipt)
    return receipt


class Tee:
    def __init__(self, *streams): self.streams = streams
    def write(self, value):
        for stream in self.streams: stream.write(value)
        return len(value)
    def flush(self):
        for stream in self.streams: stream.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=PARENT / "runs/dataset_v001")
    parser.add_argument("--output", type=Path, default=EXP / "runs/deployment_fit_v001")
    parser.add_argument("--weights", type=Path, default=EXP / "weights/event_window_v001")
    parser.add_argument("--execute", action="store_true", required=True)
    args = parser.parse_args()
    if args.output.exists() or args.weights.exists():
        raise ValueError("Preserve previous runs and weights; choose fresh paths")
    args.output.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        task="deployment_fit", completed=False, exit_code=1, fits_completed=0)
    save(args.output / "run_status.json", status)
    (args.output / "pid.txt").write_text(str(os.getpid())+"\n", encoding="ascii")
    tick = time.perf_counter()
    with (args.output / "console.log").open("x", encoding="utf-8") as log:
      with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
        try:
            import numpy as np
            import torch
            torch.set_num_threads(2)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            cfg = parent.configuration()
            protocol = read(EXP / "protocol.json")
            fixed = protocol["deployment_fit"]
            for field in ("epochs", "seed", "event_batch_size", "optimizer", "learning_rate", "weight_decay", "threads", "interop_threads"):
                assert fixed[field] == cfg["training"][field], field
            assert fixed["count"] == 1 and protocol["data"]["protected33_used"] is False
            base = parent.previous_trainer()
            sys.path.insert(0, str(RUNTIME))
            manifest, sources, index, windows, supervision, _ = parent.load_dataset(args.dataset)
            allowed = sorted(read(parent.ALLOWED)["video_ids"])
            assert len(allowed) == 121 and {e["video_id"] for e in supervision["events"]} <= set(allowed)
            fold = dict(fold_id="full121_deployment", held_out_family=None,
                train_video_ids=allowed, held_out_video_ids=[], train_rows=list(range(len(index))),
                held_out_rows=[], held_out_window_indices=[],
                train_event_indices=list(range(len(supervision["events"]))),
                train_background_windows=supervision["background_windows"])
            membership = fold_membership(windows, supervision, fold)
            copied = inspect.getsource(fit_deployment).split("    model.eval()",1)[0]
            original = inspect.getsource(parent.fit_fold).split("    model.eval()",1)[0]
            assert copied.replace("def fit_deployment(","def fit_fold(",1) == original
            save(args.output / "training_plan.json", dict(
                protocol_sha256=sha(EXP / "protocol.json"), configuration=cfg["training"],
                actual_fits=1, parent_configuration_fits=10, parent_fit_count_is_not_executed=True,
                data_manifest_sha256=sha(args.dataset / "manifest.json"), training_video_ids=allowed,
                training_events=len(supervision["events"]),
                training_positive_windows=len(membership["training_positive_window_indices"]),
                training_background_windows=len(fold["train_background_windows"]),
                normalization_rows=len(membership["normalization_rows"]),
                normalization_membership_sha256=membership["normalization_membership_sha256"],
                unchanged_training_body_verified=True,
                training_body_sha256=hashlib.sha256(original.encode("utf-8")).hexdigest(),
                checkpoint="Final epoch80", scoring_runs=0, public15_used=False, protected33_used=False))
            source_paths = [Path(__file__), EXP / "protocol.json", PARENT_TRAINER, PARENT / "protocol.json",
                parent.PREVIOUS / "code/train_event_decisions.py", parent.ALLOWED,
                *sorted((RUNTIME / "event_window_v001").glob("*.py")),
                *[parent.PREVIOUS / "versions/v001/participant/pingpang/participant/event_decision_v001" / n
                    for n in ("normalization.py", "trajectory_features.py")]]
            save(args.output / "source_seal.json", dict(
                sources_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in source_paths},
                dataset_manifest_sha256=sha(args.dataset / "manifest.json"),
                candidate_sources={k:dict(path=p.relative_to(ROOT).as_posix(),sha256=sha(p)) for k,p in sources.items()},
                python=sys.version, torch_version=torch.__version__))
            with np.load(sources["features"], allow_pickle=False) as archive:
                sequence, summary = archive["sequence"], archive["summary"]
            assert sequence.shape == (8466,15,23) and summary.shape == (8466,44)
            receipt = fit_deployment(sequence, summary, windows, supervision, fold, cfg, args.output / "fit", base)
            status["fits_completed"] = 1
            save(args.output / "run_status.json", status)
            args.weights.mkdir(parents=True)
            for name in ("model.pt", "normalization.json"):
                shutil.copyfile(args.output / "fit" / name, args.weights / name)
                assert sha(args.weights / name) == sha(args.output / "fit" / name)
            result = dict(receipt, source_seal_sha256=sha(args.output / "source_seal.json"),
                protocol_sha256=sha(EXP / "protocol.json"), dataset_manifest_sha256=sha(args.dataset / "manifest.json"),
                deployment_weights={name:dict(path=(args.weights/name).resolve().relative_to(ROOT).as_posix(),sha256=sha(args.weights/name))
                    for name in ("model.pt","normalization.json")},
                command=sys.argv, completed=True, exit_code=0, training_video_count=121,
                full_video_inference_fps=None, official_score=None, public15_used=False, protected33_used=False,
                old_trajectory_refitted=False, network_calls=0)
            save(args.output / "report.json", result)
            save(EXP / "analysis/deployment_fit_v001.json", result)
            status.update(completed=True, exit_code=0)
            print(json.dumps(result,ensure_ascii=False),flush=True)
        except BaseException:
            status["error"] = traceback.format_exc()
            traceback.print_exc()
            raise
        finally:
            status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
            save(args.output / "run_status.json", status)
            (args.output / "exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")


if __name__ == "__main__":
    main()
