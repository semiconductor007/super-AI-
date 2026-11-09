"""Train source-held-out visual contact models or fit one for deployment."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DEPLOYMENT_RUNS = ROOT / "experiments/20261109_contact_visual_shortlist/runs"
DATASET = ROOT / "experiments/20261108_channel_event_adaptation/runs/dataset_v002/dense"
ALLOW = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
LOSS_SOURCE = ROOT / "experiments/20261105_coverage_aware_events/code/train_dense_context.py"
MODEL_SOURCE = EXP / "versions/v001/participant/pingpang/participant/contact_visual_v001/model.py"
TRAINING = dict(epochs=16, seed=20261109, event_batch_size=48, background_per_event=2,
                learning_rate=.001, weight_decay=.0001, torch_threads=3, fold_workers=4,
                checkpoint="fixed_final_epoch")


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    with path.open(encoding="utf-8-sig") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def load_inputs(input_dir, classes, rgb_shape):
    manifest = read(DATASET / "manifest.json")
    frozen_paths = [DATASET / name for name in ("index.jsonl", "supervision.json", "folds.json")]
    hashes = {path.name: sha(path) for path in frozen_paths}
    if any(manifest["output_sha256"][name] != digest for name, digest in hashes.items()):
        raise ValueError("Frozen development labels or candidate indexes differ")
    allow = set(read(ALLOW)["video_ids"])
    original = lines(frozen_paths[0])
    if len(allow) != 121 or {row["video_id"] for row in original} - allow:
        raise ValueError("Candidate pool outside development121")
    expected = sorted((r for r in original if r["view"] == "augmented"), key=lambda r:r["row_index"])
    rows = lines(input_dir / "rows.jsonl")
    keys = ("row_index", "candidate_id", "physical_candidate_id", "video_id", "native_frame", "native_pts_seconds")
    if len(rows) != len(expected) or any(
            row["array_index"] != i or any(row[k] != ref[k] for k in keys)
            for i, (row, ref) in enumerate(zip(rows, expected))):
        raise ValueError("Image crop rows do not match all frozen augmented candidates in order")
    rgb = np.load(input_dir / "rgb.npy", mmap_mode="r", allow_pickle=False)
    temporal = np.load(input_dir / "time_features.npy", allow_pickle=False)
    if rgb.shape != (len(rows), *rgb_shape) or rgb.dtype != np.uint8 or temporal.shape != (len(rows), 3, 2):
        raise ValueError("Unexpected image or temporal array dimensions")
    mask = temporal[:, :, 1]
    if (temporal.dtype != np.float32 or not np.isfinite(temporal).all() or
            not np.isin(mask, [0, 1]).all() or not np.all(mask[:, 1] == 1) or
            not np.all(temporal[:, 1, 0] == 0)):
        raise ValueError("Bad temporal mask or center timestamp")
    idx = {row["row_index"]: i for i,row in enumerate(rows)}
    if len(idx) != len(rows) or len({r["physical_candidate_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate augmented candidate")
    supervision, split = read(frozen_paths[1]), read(frozen_paths[2])
    if supervision["classes"] != {name: i for i, name in enumerate(classes)} or set(split["video_groups"]) != allow:
        raise ValueError("Frozen classes or video groups differ")
    events = []
    for bag in supervision["bags"]:
        if bag["view"] != "augmented":
            continue
        indices = [idx[i] for i in bag["indices"]]
        if not indices or any(rows[i]["video_id"] != bag["video_id"] for i in indices):
            raise ValueError("Event interval includes an unrelated image row")
        events.append((bag["video_id"], bag["class_id"], indices))
    backgrounds = [idx[i] for i in supervision["background_indices"] if i in idx]
    if set(backgrounds) & {i for _, _, event in events for i in event}:
        raise ValueError("An event row was also labeled background")
    fold_keys = ("fold_id", "held_out_family", "train_video_ids", "held_out_video_ids")
    folds = [{key: row[key] for key in fold_keys} for row in split["folds"]]
    heldout = Counter()
    for fold in folds:
        train, held = set(fold["train_video_ids"]), set(fold["held_out_video_ids"])
        if train & held or train | held != allow or {split["video_groups"][v] for v in held} != {fold["held_out_family"]}:
            raise ValueError("Split differs from the source-held-out design")
        heldout.update(held)
    if len(folds) != 10 or set(heldout) != allow or any(n != 1 for n in heldout.values()):
        raise ValueError("Every development video must be held out exactly once")
    receipt = read(input_dir / "receipt.json")
    if (receipt["candidate_index_sha256"] != hashes["index.jsonl"] or
            receipt["allowlist_sha256"] != sha(ALLOW) or receipt["videos"] != len(allow)):
        raise ValueError("Image crop receipt does not match the development inputs")
    for name in ("rgb.npy", "time_features.npy", "rows.jsonl"):
        hashes[name] = sha(input_dir / name)
        if hashes[name] != receipt["files"][name]["sha256"]:
            raise ValueError(f"Image crop differs from its completed receipt: {name}")
    hashes["receipt.json"] = sha(input_dir / "receipt.json")
    return rgb, temporal, rows, events, backgrounds, folds, hashes


def train_batch(model, optimizer, rgb, temporal, events, backgrounds, loss_terms):
    chosen, bags, classes = [], [], []
    for _, kind, indices in events:
        bags.append(list(range(len(chosen), len(chosen)+len(indices))))
        chosen.extend(indices)
        classes.append(kind)
    event_rows = len(chosen)
    chosen.extend(backgrounds)
    logits = model(torch.from_numpy(rgb[chosen]), torch.from_numpy(temporal[chosen]))
    target, other_contact = loss_terms(logits[:event_rows], bags, classes)
    event_loss = (target + other_contact).mean()
    background_loss = -torch.log_softmax(logits[event_rows:], dim=-1)[:, 2].mean()
    loss = .5 * (event_loss + background_loss)
    if not torch.isfinite(loss):
        raise ValueError("Non-finite visual training loss")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return float(event_loss.detach()), float(background_loss.detach())


def fit_fold(folder, fold, data, model_api, loss_terms):
    rgb, temporal, rows, all_events, all_backgrounds = data
    train, held = set(fold["train_video_ids"]), set(fold["held_out_video_ids"])
    events = [e for e in all_events if e[0] in train]
    backgrounds = [i for i in all_backgrounds if rows[i]["video_id"] in train]
    n_backgrounds = TRAINING["background_per_event"] * len(events)
    if not events or len(backgrounds) < n_backgrounds:
        raise ValueError("Insufficient legal training-side events or background candidates")
    folder.mkdir(exist_ok=False)
    torch.manual_seed(TRAINING["seed"])
    rng = np.random.default_rng(TRAINING["seed"])
    model = model_api.ContactVisualModel().train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=TRAINING["learning_rate"],
                                  weight_decay=TRAINING["weight_decay"])
    batch_size = TRAINING["event_batch_size"]
    started, steps = time.perf_counter(), 0
    with (folder/"epochs.jsonl").open("x", encoding="utf-8") as stream:
        for epoch in range(TRAINING["epochs"]):
            order = rng.permutation(len(events))
            bg = rng.choice(backgrounds, size=n_backgrounds, replace=False)
            event_loss, background_loss = [], []
            for start in range(0, len(events), batch_size):
                batch = [events[i] for i in order[start:start+batch_size]]
                ratio = TRAINING["background_per_event"]
                negatives = bg[start*ratio:(start+len(batch))*ratio].tolist()
                el, bl = train_batch(model, optimizer, rgb, temporal, batch, negatives, loss_terms)
                event_loss.append(el)
                background_loss.append(bl)
                steps += 1
            stream.write(json.dumps(dict(epoch=epoch+1, event_loss=float(np.mean(event_loss)),
                background_loss=float(np.mean(background_loss)), optimizer_steps=steps), allow_nan=False)+"\n")
            stream.flush()
    fit_seconds = time.perf_counter()-started
    checkpoint = folder/"model.pt"
    torch.save(dict(model_state_dict=model.state_dict(), classes=model_api.CLASSES, training=TRAINING), checkpoint)
    model.eval()
    held_indices = [i for i,r in enumerate(rows) if r["video_id"] in held]
    predictions = {vid:{} for vid in sorted(held)}
    with torch.inference_mode():
        for start in range(0, len(held_indices), 256):
            indices = held_indices[start:start+256]
            values = torch.softmax(model(torch.from_numpy(rgb[indices]), torch.from_numpy(temporal[indices])), -1)
            for i, probs in zip(indices, values.tolist()):
                predictions[rows[i]["video_id"]][rows[i]["physical_candidate_id"]] = probs
    receipt = dict(fold=fold["fold_id"], heldout_family=fold["held_out_family"], train_events=len(events),
                   event_classes=dict(Counter(k for _,k,_ in events)), available_backgrounds=len(backgrounds),
                   backgrounds_per_epoch=n_backgrounds, heldout_candidates=len(held_indices),
                   fit_seconds=fit_seconds, optimizer_steps=steps, model_sha256=sha(checkpoint))
    save(folder/"fit_receipt.json", receipt)
    print(json.dumps(receipt, allow_nan=False), flush=True)
    return predictions, receipt


def configure_torch():
    torch.set_num_threads(TRAINING["torch_threads"])
    torch.set_num_interop_threads(1)


def prepare_worker(input_dir, rows, events, backgrounds):
    global worker_data, worker_model, worker_loss
    configure_torch()
    worker_model = module("contact_visual_model", MODEL_SOURCE)
    worker_loss = module("frozen_dense_loss", LOSS_SOURCE).event_loss_terms
    rgb = np.load(input_dir / "rgb.npy", mmap_mode="r", allow_pickle=False)
    temporal = np.load(input_dir / "time_features.npy", allow_pickle=False)
    worker_data = rgb, temporal, rows, events, backgrounds


def fit_worker(folder, fold):
    return fit_fold(folder, fold, worker_data, worker_model, worker_loss)


def check(model_api, loss_terms):
    rng = np.random.default_rng(TRAINING["seed"])
    rgb = rng.integers(0, 256, (144, *model_api.RGB_SHAPE), dtype=np.uint8)
    temporal = np.broadcast_to(np.asarray([[-.08, 1.], [0., 1.], [.08, 1.]], np.float32), (144, 3, 2)).copy()
    model = model_api.ContactVisualModel()
    temporal[0, 0, 1] = 0
    different = rgb[0:1].copy()
    different[:, 0] = 255-different[:, 0]
    with torch.no_grad():
        a = model(torch.from_numpy(rgb[0:1]), torch.from_numpy(temporal[0:1]))
        b = model(torch.from_numpy(different), torch.from_numpy(temporal[0:1]))
    assert torch.equal(a, b) and a.shape == (1, 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    events = [("fixture", i % 2, [i]) for i in range(48)]
    negatives = list(range(48, 144))
    before = next(model.parameters()).detach().clone()
    start = time.perf_counter()
    for _ in range(6):
        train_batch(model, optimizer, rgb, temporal, events, negatives, loss_terms)
    assert not torch.equal(before, next(model.parameters()).detach())
    print(json.dumps(dict(finite_shape_and_mask_checks=True, parameters=sum(p.numel() for p in model.parameters()),
                          synthetic_step_seconds=(time.perf_counter()-start)/6, real_training_runs=0)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--deployment", action="store_true",
                        help="Fit the fixed recipe on the full development121 pool without evaluation")
    args = parser.parse_args()
    model_api = module("contact_visual_model", MODEL_SOURCE)
    if args.check:
        configure_torch()
        loss_terms = module("frozen_dense_loss", LOSS_SOURCE).event_loss_terms
        check(model_api, loss_terms)
        return
    if args.inputs is None or args.output is None:
        parser.error("--inputs and a new --output are required")
    output = args.output.resolve()
    runs = DEPLOYMENT_RUNS if args.deployment else EXP / "runs"
    if not output.is_relative_to(runs):
        parser.error(f"--output must be inside {runs}")
    output.mkdir(parents=True, exist_ok=False)
    status = dict(exit_code=1, completed=False, started_utc=datetime.now(timezone.utc).isoformat(),
                  command=sys.argv, python=sys.executable, torch=torch.__version__,
                  training=TRAINING, protected33_used=False, public15_used=False, external130_used=False,
                  training_runs=0, deployment_fit=args.deployment)
    save(output / "run_status.json", status)
    try:
        input_dir = args.inputs.resolve()
        rgb, temporal, rows, events, backgrounds, folds, hashes = load_inputs(
            input_dir, model_api.CLASSES, model_api.RGB_SHAPE)
        status["input_sha256"] = hashes
        status["code_sha256"] = {p.name:sha(p) for p in (Path(__file__), MODEL_SOURCE, LOSS_SOURCE)}
        if args.deployment:
            configure_torch()
            training_videos = sorted(read(ALLOW)["video_ids"])
            fold = dict(fold_id="deployment", held_out_family=None, train_video_ids=training_videos,
                        held_out_video_ids=[])
            loss_terms = module("frozen_dense_loss", LOSS_SOURCE).event_loss_terms
            _, receipt = fit_fold(output / "deployment", fold,
                                  (rgb, temporal, rows, events, backgrounds), model_api, loss_terms)
            status.update(exit_code=0, completed=True, training_runs=1, train_video_ids=training_videos,
                          candidates=len(rows), checkpoint="deployment/model.pt", fit=receipt)
            return
        probabilities, receipts = {}, []
        with ProcessPoolExecutor(max_workers=TRAINING["fold_workers"], initializer=prepare_worker,
                                 initargs=(input_dir, rows, events, backgrounds)) as pool:
            work = [pool.submit(fit_worker, output / f"fold_{fold['fold_id']:02d}", fold) for fold in folds]
            for completed in work:
                prediction, receipt = completed.result()
                assert not probabilities.keys() & prediction.keys()
                probabilities.update(prediction)
                receipts.append(receipt)
                status["training_runs"] += 1
                save(output / "run_status.json", status)
        assert sum(map(len, probabilities.values())) == len(rows) and len(probabilities) == 121
        artifact = output / "probabilities_by_video.json"
        save(artifact, probabilities)
        status.update(exit_code=0, completed=True, candidates=len(rows),
                      predictions_sha256=sha(artifact), folds=receipts)
    except Exception:
        status["error"] = traceback.format_exc()
        raise
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save(output / "run_status.json", status)


if __name__ == "__main__":
    main()
