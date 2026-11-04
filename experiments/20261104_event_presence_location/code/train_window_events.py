"""Ten source-held-out presence/location fits on fixed native candidate windows.

--prepare-plan freezes configuration and legal normalization membership without
fitting. Actual training requires --execute and a fresh output directory.
"""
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

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUNTIME = EXP / "versions/v001/participant/pingpang/participant"
PREVIOUS = ROOT / "experiments/20261104_event_decision_rebuild"
SPATIAL_REFERENCE = ROOT / "experiments/20261104_spatial_event_context/runs/lofo_v001/report.json"
ALLOWED = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def membership_sha(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode("ascii")).hexdigest()


def previous_trainer():
    path = PREVIOUS / "code/train_event_decisions.py"
    spec = importlib.util.spec_from_file_location("previous_event_training", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configuration():
    cfg = read(EXP / "protocol.json")
    assert cfg["training"] == dict(fits=10, epochs=80, seed=20261103, event_batch_size=64,
        optimizer="AdamW", learning_rate=.001, weight_decay=.0001, threads=2, interop_threads=1,
        checkpoint="Final fixed80, no early stopping or source/public-driven parameter search")
    assert cfg["data"]["development"] == 121 and cfg["data"]["protected33_used"] is False
    return cfg


def load_dataset(path):
    manifest = read(path / "manifest.json")
    for name, digest in manifest["output_sha256"].items():
        assert sha(path / name) == digest, "Prepared dataset changed: " + name
    sources = {name: ROOT / manifest[name]["path"] for name in ("features", "index")}
    for name, source in sources.items():
        assert sha(source) == manifest[name]["sha256"], "Original candidate source changed: " + name
    index = lines(sources["index"])
    windows = read(path / "windows.json")
    supervision = read(path / "supervision.json")
    folds = read(path / "folds.json")["folds"]
    allowed = set(read(ALLOWED)["video_ids"])
    assert len(allowed) == 121 and len(index) == len(windows) == 8466 and len(folds) == 10
    assert {r["video_id"] for r in index} <= allowed
    assert [r["row_index"] for r in index] == list(range(len(index)))
    assert [w["window_index"] for w in windows] == list(range(len(windows)))
    for w in windows:
        assert w["center_row_index"] in w["member_rows"]
        assert all(index[i]["video_id"] == w["video_id"] for i in w["member_rows"])
    for f in folds:
        assert set(f["train_video_ids"]).isdisjoint(f["held_out_video_ids"])
        assert set(f["train_video_ids"]) | set(f["held_out_video_ids"]) == allowed
        assert all(index[i]["camera_family"] != f["held_out_family"] for i in f["train_rows"])
        assert all(index[i]["camera_family"] == f["held_out_family"] for i in f["held_out_rows"])
        assert {windows[i]["center_row_index"] for i in f["held_out_window_indices"]} == set(f["held_out_rows"])
    return manifest, sources, index, windows, supervision, folds


def fold_membership(windows, supervision, fold):
    events = [supervision["events"][i] for i in fold["train_event_indices"]]
    positive_indices = [i for event in events for i in event["positive_window_indices"]]
    positive = [supervision["positive_windows"][i] for i in positive_indices]
    backgrounds = fold["train_background_windows"]
    window_indices = sorted({p["window_index"] for p in positive} | set(backgrounds))
    legal_rows = sorted({i for wi in window_indices for i in windows[wi]["member_rows"]})
    assert events and backgrounds and legal_rows
    assert len(positive_indices) == len(set(positive_indices))
    assert set(legal_rows) <= set(fold["train_rows"])
    assert not set(legal_rows) & set(fold["held_out_rows"])
    assert not set(window_indices) & set(fold["held_out_window_indices"])
    assert set(backgrounds) <= set(supervision["background_windows"])
    for event in events:
        assert event["video_id"] in fold["train_video_ids"] and event["positive_window_indices"]
        for pi in event["positive_window_indices"]:
            p = supervision["positive_windows"][pi]
            assert p["event_id"] == event["event_id"] and p["class_id"] == event["class_id"] in (0, 1)
            assert p["positive_rows"] and set(p["positive_rows"]) <= set(windows[p["window_index"]]["member_rows"])
    return dict(fold=fold, normalization_rows=legal_rows, training_window_indices=window_indices,
        training_positive_window_indices=positive_indices,
        normalization_membership_sha256=membership_sha(legal_rows))


def prepare_plan(dataset):
    cfg = configuration()
    _, sources, index, windows, supervision, folds = load_dataset(dataset)
    rows = []
    for fold in folds:
        member = fold_membership(windows, supervision, fold)
        rows.append(dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
            train_video_ids=fold["train_video_ids"], held_out_video_ids=fold["held_out_video_ids"],
            training_events=len(fold["train_event_indices"]),
            positive_windows=len(member["training_positive_window_indices"]),
            background_windows=len(fold["train_background_windows"]),
            normalization_rows=len(member["normalization_rows"]),
            normalization_membership_sha256=member["normalization_membership_sha256"],
            held_out_rows=len(fold["held_out_rows"]), held_out_windows=len(fold["held_out_window_indices"])))
    return dict(prepared=True, protocol_sha256=sha(EXP / "protocol.json"),
        dataset=str(dataset.resolve()), dataset_manifest_sha256=sha(dataset / "manifest.json"),
        configuration=cfg, candidates=len(index), windows=len(windows), folds=rows,
        candidate_sources={k: dict(path=str(p.resolve()), sha256=sha(p)) for k, p in sources.items()},
        normalization="Unique candidate union of legal training positive and background windows; held-out rows excluded",
        minibatch="Physical events once per epoch, all positive windows per event; encode union of candidate rows once per batch",
        objective="0.5 * mean_over_events(mean_over_positive_windows(presence_CE + conditional_location_interval_NLL)) + 0.5 * mean_background_CE",
        checkpoint="Epoch80 only", training_fits=0, optimizer_steps=0, scoring_runs=0,
        public15_used=False, protected33_used=False, network_calls=0)


def fit_fold(sequence, summary, windows, supervision, fold, cfg, path, base):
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
    held = np.asarray(fold["held_out_rows"], dtype=np.int64)
    held_windows = np.asarray(fold["held_out_window_indices"], dtype=np.int64)
    held_local = {int(i): j for j, i in enumerate(held)}
    with torch.inference_mode():
        tick = time.perf_counter()
        embeddings = torch.cat([model.encode(x[chunk], z[chunk]) for chunk in
            np.array_split(held, max(1, math.ceil(len(held) / 512)))])
        encode_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        location_logits = model.location(embeddings).numpy()
        location_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        presence = []
        for chunk in np.array_split(held_windows, max(1, math.ceil(len(held_windows) / 512))):
            member_rows = [[held_local[i] for i in windows[wi]["member_rows"]] for wi in chunk]
            presence.append(torch.softmax(model.window_logits(embeddings, member_rows), -1).numpy())
        presence_probabilities = np.concatenate(presence)
        presence_seconds = time.perf_counter() - tick
    torch.save(dict(model_state_dict=model.state_dict(), seed=train["seed"], epoch=epoch,
        classes=["table_contact", "racket_hit", "background"], location_classes=["table_contact", "racket_hit"],
        architecture="WindowEventModel", held_out_family=fold["held_out_family"]), path / "model.pt")
    np.save(path / "held_out_presence_probabilities.npy", presence_probabilities)
    np.save(path / "held_out_location_logits.npy", location_logits)
    receipt = dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
        training_events=len(events), training_positive_windows=len(membership["training_positive_window_indices"]),
        training_background_windows=len(bg), normalization_rows=len(legal),
        normalization_membership_sha256=membership["normalization_membership_sha256"],
        held_out_rows=len(held), held_out_windows=len(held_windows), epochs=epoch,
        optimizer_steps=epoch * batches, encoded_training_rows_across_batches=encoded_rows,
        fit_seconds=fit_seconds, held_out_encode_seconds=encode_seconds,
        held_out_location_seconds=location_seconds, held_out_presence_seconds=presence_seconds,
        held_out_model_seconds=encode_seconds + location_seconds + presence_seconds,
        model_sha256=sha(path / "model.pt"), normalization_sha256=sha(path / "normalization.json"),
        membership_sha256=sha(path / "membership.json"), parameters=sum(p.numel() for p in model.parameters()))
    save(path / "fit_result.json", receipt)
    return held, held_windows, location_logits, presence_probabilities, receipt


def evaluate(output, index, windows, presence, locations, supervision, base):
    import numpy as np
    from event_window_v001.selection import select_window_events
    spec = importlib.util.spec_from_file_location("window_timeline_evaluator", base.SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    timeline_path = base.RESERVOIR / "training/timeline.json"
    timeline = read(timeline_path)
    allowed = set(read(ALLOWED)["video_ids"])
    assert {v["clip_id"] for v in timeline["clips"]} == allowed
    old_report = read(PREVIOUS / "runs/lofo_v001/report.json")
    assert old_report["evaluation"]["evaluator_sha256"] == sha(base.SCORER)
    assert old_report["evaluation"]["timeline_sha256"] == sha(timeline_path)
    by_video, windows_by_video = defaultdict(list), defaultdict(list)
    for row in index:
        by_video[row["video_id"]].append(row)
    for window in windows:
        windows_by_video[window["video_id"]].append(window)
    predicted, decoding_rows = [], []
    tick = time.perf_counter()
    for vid in sorted(allowed):
        start = time.perf_counter()
        rows, video_windows = by_video[vid], windows_by_video[vid]
        if rows:
            local = {r["row_index"]: i for i, r in enumerate(rows)}
            local_rows = [dict(r, row_index=i) for i, r in enumerate(rows)]
            local_windows = [dict(w, center_row_index=local[w["center_row_index"]],
                member_rows=[local[i] for i in w["member_rows"]]) for w in video_windows]
            chosen = select_window_events(local_rows, local_windows,
                presence[[w["window_index"] for w in video_windows]],
                locations[[r["row_index"] for r in rows]], minimum_separation_seconds=.08)
            predicted.extend(dict(clip_id=vid, native_frame_id=p["frame_id"], **p) for p in chosen)
        else:
            chosen = []
        decoding_rows.append(dict(video_id=vid, candidates=len(rows), windows=len(video_windows),
            selected=len(chosen), decoding_seconds=time.perf_counter() - start))
    decoding_seconds = time.perf_counter() - tick
    controls = dict(parent=base.PREVIOUS / "parent", previous_complete_2d=PREVIOUS / "runs/lofo_v001/evaluation/full_pool")
    arms = {name: read(path / "predictions.json") for name, path in controls.items()}
    arms["window_events"] = predicted
    report, details, full_details = {}, {}, {}
    for arm, predictions in arms.items():
        save(output / arm / "predictions.json", predictions)
        report[arm] = {}
        full_details[arm] = {}
        for name, tolerance in (("strict", 0.), ("tolerance40ms", .04)):
            result = scorer.evaluate(timeline, predictions, tolerance)
            save(output / arm / (name + ".json"), result)
            report[arm][name] = base.compact(result)
            full_details[arm][name] = result
            if name == "strict":
                details[arm] = result
                if arm in controls:
                    original = read(controls[arm] / "strict.json")
                    assert result["metrics_on_evaluable_regions"] == original["metrics_on_evaluable_regions"]
                    assert result["matching"] == original["matching"]
    assert details["window_events"]["metrics_on_evaluable_regions"]["tp"] + details["window_events"]["metrics_on_evaluable_regions"]["fn"] == 680
    old_missing = set(details["previous_complete_2d"]["missed_event_ids"])
    new_missing = set(details["window_events"]["missed_event_ids"])
    changes = dict(recovered_event_ids=sorted(old_missing - new_missing), lost_event_ids=sorted(new_missing - old_missing))
    save(output / "matched_event_changes.json", changes)
    no_window_ids = {r["event_id"] for r in supervision["unrepresented_events"] if r["class_id"] == 0}
    represented_ids = {r["event_id"] for r in supervision["events"] if r["class_id"] == 0}
    assert len(no_window_ids | represented_ids) == 680 and not no_window_ids & represented_ids
    coverage_recall = {}
    for arm in arms:
        coverage_recall[arm] = {}
        for tolerance in ("strict", "tolerance40ms"):
            missed = set(full_details[arm][tolerance]["missed_event_ids"])
            coverage_recall[arm][tolerance] = {}
            for name, event_ids in (("without_legal_positive_window", no_window_ids),
                                    ("with_legal_positive_window", represented_ids)):
                matched = sorted(event_ids - missed)
                coverage_recall[arm][tolerance][name] = dict(total_events=len(event_ids),
                    matched_events=len(matched), recall=len(matched) / len(event_ids), matched_event_ids=matched)
    save(output / "supervision_coverage_recall.json", coverage_recall)
    save(output / "decoding_cost.json", dict(total_seconds=decoding_seconds, per_video=decoding_rows,
        scope="Actual shared selector including per-video row mapping on cached OOF outputs, not full-video FPS"))
    spatial = read(SPATIAL_REFERENCE)
    return dict(arms=report, matched_event_changes={k: len(v) for k, v in changes.items()},
        supervision_coverage_recall={a: {t: {g: {k: v for k, v in r.items() if k != "matched_event_ids"}
            for g, r in groups.items()} for t, groups in scores.items()} for a, scores in coverage_recall.items()},
        controls_metric_and_matching_exact=True, selection_seconds=decoding_seconds,
        zero_candidate_video_ids=sorted(allowed - set(r["video_id"] for r in index)),
        evaluator_sha256=sha(base.SCORER), timeline_sha256=sha(timeline_path),
        spatial_prior_reference=dict(source=str(SPATIAL_REFERENCE.relative_to(ROOT)), sha256=sha(SPATIAL_REFERENCE),
            metrics=spatial["evaluation"]["arms"]["full_spatial"], new_fits=0, new_decoding=0),
        full_video_inference_fps=None, official_score=None, independent_generalization=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare-plan", action="store_true")
    actions.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Use a new output path; preserve previous evidence")
    if args.prepare_plan:
        plan = prepare_plan(args.dataset)
        save(args.output, plan)
        print(json.dumps(dict(prepared=True, candidates=plan["candidates"], windows=plan["windows"],
            folds=len(plan["folds"]), training_fits=0)), flush=True)
        return
    out = args.output
    out.mkdir(parents=True)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=1, fits_completed=0)
    save(out / "run_status.json", status)
    (out / "pid.txt").write_text(str(os.getpid()) + "\n", encoding="ascii")
    try:
        import numpy as np
        import torch
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        torch.use_deterministic_algorithms(True)
        base = previous_trainer()
        sys.path.insert(0, str(RUNTIME))
        cfg = configuration()
        save(out / "effective_configuration.json", cfg)
        manifest, sources, index, windows, supervision, folds = load_dataset(args.dataset)
        save(out / "training_plan.json", prepare_plan(args.dataset))
        with np.load(sources["features"], allow_pickle=False) as archive:
            sequence, summary = archive["sequence"], archive["summary"]
        assert sequence.shape == (len(index), 15, 23) and summary.shape == (len(index), 44)
        source_paths = [Path(__file__), EXP / "protocol.json", PREVIOUS / "code/train_event_decisions.py",
            *sorted((RUNTIME / "event_window_v001").glob("*.py")),
            *[PREVIOUS / "versions/v001/participant/pingpang/participant/event_decision_v001" / n
              for n in ("normalization.py", "trajectory_features.py")]]
        save(out / "source_seal.json", dict(dataset_manifest_sha256=sha(args.dataset / "manifest.json"),
            sources_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths},
            torch_version=torch.__version__, python=sys.version))
        presence = np.full((len(windows), 3), np.nan, dtype=np.float32)
        locations = np.full((len(index), 2), np.nan, dtype=np.float32)
        seen_rows, seen_windows = np.zeros(len(index), dtype=np.int32), np.zeros(len(windows), dtype=np.int32)
        receipts = []
        for fold in folds:
            held, held_windows, loc, probs, receipt = fit_fold(sequence, summary, windows, supervision,
                fold, cfg, out / "folds" / f"{fold['fold_id']:02d}", base)
            locations[held], presence[held_windows] = loc, probs
            seen_rows[held] += 1
            seen_windows[held_windows] += 1
            receipts.append(receipt)
            status["fits_completed"] += 1
            save(out / "run_status.json", status)
            print(f"fold {fold['fold_id']} complete: {receipt['fit_seconds']:.1f}s", flush=True)
        assert np.all(seen_rows == 1) and np.all(seen_windows == 1)
        assert np.isfinite(presence).all() and np.isfinite(locations).all()
        np.save(out / "oof_presence_probabilities.npy", presence)
        np.save(out / "oof_location_logits.npy", locations)
        with (out / "oof_window_presence.jsonl").open("x", encoding="utf-8") as stream:
            for w in windows:
                stream.write(json.dumps(dict(window_id=w["window_id"], window_index=w["window_index"],
                    video_id=w["video_id"], center_frame=w["center_frame"],
                    probabilities=presence[w["window_index"]].tolist())) + "\n")
        with (out / "oof_candidate_location.jsonl").open("x", encoding="utf-8") as stream:
            for row in index:
                stream.write(json.dumps(dict(candidate_id=row["candidate_id"], row_index=row["row_index"],
                    video_id=row["video_id"], native_frame=row["native_frame"],
                    held_out_family=row["camera_family"], location_logits=locations[row["row_index"]].tolist())) + "\n")
        evaluation = evaluate(out / "evaluation", index, windows, presence, locations, supervision, base)
        save(out / "report.json", dict(protocol_sha256=sha(EXP / "protocol.json"),
            dataset_manifest_sha256=sha(args.dataset / "manifest.json"), fits=receipts, evaluation=evaluation,
            training_fits=len(receipts), final_full121_fit=False, public15_used=False, protected33_used=False))
        status.update(completed=True, exit_code=0)
        print(json.dumps({a: r["strict"]["metrics"] for a, r in evaluation["arms"].items()}), flush=True)
    except BaseException:
        status.update(error=traceback.format_exc())
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start)
        save(out / "run_status.json", status)
        (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
