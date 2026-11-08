"""One frozen T/TV comparison; no image forward, threshold search or scoring.

T is the original DenseContextModel. TV adds frozen per-frame RGB features.
Both reuse the original event-bag, competing-contact and background objective.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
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
OLD = ROOT / "experiments/20261105_coverage_aware_events"
RUNTIME = OLD / "versions/v001/participant/pingpang"
LOCAL = EXP / "versions/v001/participant/pingpang/participant"
DATASET = OLD / "runs/dataset_v001"
CONFIG = dict(epochs=80, seed=20261103, event_batch_size=64, optimizer="AdamW",
              learning_rate=.001, weight_decay=.0001, threads=2, interop_threads=1,
              checkpoint="fixed_final_epoch", arms=["T", "TV"], normalization_epsilon=1e-6)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8-sig").splitlines() if s.strip()]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def relative(path):
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return str(path)


def digest_rows(rows):
    return hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()


def export_numpy_state(state, metadata, out):
    """Transport-safe, lossless state_dict alongside the normal checkpoint."""
    arrays = {key: tensor.detach().cpu().numpy() for key, tensor in state.items()}
    archive = out / "model_state.npz"
    np.savez_compressed(archive, **arrays)
    manifest = dict(schema="local_visual_numpy_state.v1", checkpoint_metadata=metadata,
        archive=dict(path=archive.name, sha256=sha(archive)),
        tensors={key: dict(shape=list(value.shape), dtype=str(value.dtype)) for key, value in arrays.items()},
        reconstruction="Load npz with allow_pickle=False; torch.from_numpy each named array; model.load_state_dict(state, strict=True)")
    save(out / "model_state_manifest.json", manifest)
    return manifest


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, value):
        for stream in self.streams:
            stream.write(value)
        return len(value)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def runtime_modules():
    sys.path.insert(0, str(RUNTIME))
    import participant
    if str(LOCAL) not in participant.__path__:
        participant.__path__.append(str(LOCAL))
    from participant.dense_context_v001.model import DenseContextModel
    from participant.local_visual_v001.model import VisualDenseContextModel
    from participant.event_decision_v001 import normalization, trajectory_features
    old = module("local_visual_original_training", OLD / "code/train_dense_context.py")
    return old, DenseContextModel, VisualDenseContextModel, normalization, trajectory_features


def device_event_loss_terms(logits, bag_rows, classes):
    """The frozen loss with its index/mask tensors placed on logits.device."""
    import torch
    if len(bag_rows) != len(classes) or not bag_rows or any(c not in (0, 1) for c in classes):
        raise ValueError("Expected nonempty contact bags and the original class order")
    width = max(len(b) for b in bag_rows)
    padded = np.zeros((len(bag_rows), width), dtype=np.int64)
    mask = np.zeros_like(padded, dtype=bool)
    for i, rows in enumerate(bag_rows):
        if not rows:
            raise ValueError("Empty event bag")
        padded[i, :len(rows)], mask[i, :len(rows)] = rows, True
    members = torch.as_tensor(padded, device=logits.device)
    valid = torch.as_tensor(mask, device=logits.device)
    kinds = torch.tensor(classes, dtype=torch.long, device=logits.device)
    logp = torch.log_softmax(logits, dim=-1)
    target_logp = logp[members, kinds[:, None]].masked_fill(~valid, -torch.inf)
    target_mil = -target_logp.max(dim=1).values
    bag_logits = logits[members]
    allowed_classes = torch.stack((kinds, torch.full_like(kinds, 2)), dim=1)
    allowed_logits = bag_logits.gather(2, allowed_classes[:, None, :].expand(-1, width, -1))
    forbidden_nll = torch.logsumexp(bag_logits, dim=-1)-torch.logsumexp(allowed_logits, dim=-1)
    other_contact = forbidden_nll.masked_fill(~valid, 0.).sum(dim=1)/valid.sum(dim=1)
    return target_mil, other_contact


def load_visual_cache(cache, index):
    """Validate identity first. Only the development-only dense index is allowed."""
    cache = Path(cache).resolve()
    manifest_path = cache / "feature_manifest.json"
    manifest = read(manifest_path)
    if manifest.get("schema") != "local_visual_feature_cache.v1":
        raise ValueError("Unexpected visual feature cache schema")
    # Asset entries may live beside the cache or in the fixed plan directory.
    if manifest.get("complete") is not True or manifest.get("model", {}).get("trainable_parameters") != 0:
        raise ValueError("Only a complete, frozen-encoder cache may train the heads")
    assets = manifest.get("assets", manifest)
    required = ("plan", "rows", "slots", "features")
    paths = {}
    for key in required:
        ref = assets.get(key)
        if not isinstance(ref, dict) or not {"path", "sha256"} <= set(ref):
            raise ValueError("Feature manifest lacks sealed asset: " + key)
        path = Path(ref["path"])
        if not path.is_absolute():
            path = cache / path
        path = path.resolve()
        if sha(path) != ref["sha256"]:
            raise ValueError("Visual asset SHA differs: " + key)
        paths[key] = path
    plan, rows = read(paths["plan"]), lines(paths["rows"])
    if plan.get("schema") != "local_visual_feature_plan.v1" or len(rows) != len(index):
        raise ValueError("Feature plan or candidate count differs")
    for i, (row, original) in enumerate(zip(rows, index)):
        if row["feature_index"] != i or row["row_index"] != i or any(
            row[k] != original[k] for k in ("candidate_id", "video_id", "native_frame", "native_pts_seconds")):
            raise ValueError("Visual candidate identity differs at row " + str(i))
    with np.load(paths["features"], allow_pickle=False) as data:
        features = data["features"]
        valid = data["valid"]
        if features.shape != (len(index), 576) or features.dtype != np.float32:
            raise ValueError("Expected one float32 576-dimensional vector per native candidate frame")
        if valid.shape != (len(index),) or valid.dtype != np.bool_ or not np.isfinite(features).all():
            raise ValueError("Invalid frame feature availability or nonfinite features")
        for name, expected in (("video_index", [r["video_index"] for r in rows]),
                               ("frame_id", [r["native_frame"] for r in rows]),
                               ("pts", [r["native_pts_seconds"] for r in rows])):
            if not np.array_equal(data[name], np.asarray(expected)):
                raise ValueError("Feature frame mapping differs: " + name)
    with np.load(paths["slots"], allow_pickle=False) as data:
        indices = data["feature_indices"]
        mask = data["mask"]
        delta = data["actual_delta_seconds"]
        offsets = data["target_offsets_seconds"]
    shape = (len(index), 15)
    if indices.shape != shape or mask.shape != shape or delta.shape != shape:
        raise ValueError("Visual slot array shape differs")
    if not np.array_equal(offsets, .04*np.arange(-7, 8)):
        raise ValueError("Visual temporal offsets changed")
    if mask.dtype != np.bool_ or not np.array_equal(mask, indices >= 0):
        raise ValueError("Invalid visual missing-slot sentinel")
    if (indices[mask] >= len(index)).any() or (indices[~mask] != -1).any():
        raise ValueError("Visual frame index is out of range")
    vids = np.asarray([r["video_id"] for r in rows])
    rr, ss = np.nonzero(mask)
    if np.any(vids[indices[rr, ss]] != vids[rr]):
        raise ValueError("Visual slot crossed a source video")
    if not valid[indices[mask]].all():
        raise ValueError("A planned visual slot references a failed image feature")
    actual = np.asarray([r["native_pts_seconds"] for r in rows])
    expected = actual[indices[rr, ss]] - actual[rr]
    if not np.allclose(delta[rr, ss], expected, atol=1e-7, rtol=0):
        raise ValueError("Visual slot actual PTS delta differs")
    if np.any(np.abs(expected-offsets[ss]) > .06+1e-7) or np.any(delta[~mask] != 0):
        raise ValueError("Visual slot tolerance or missing delta changed")
    return dict(features=features, valid=valid, indices=indices, mask=mask, delta=delta,
                rows=rows, manifest=manifest, paths=paths, manifest_path=manifest_path)


def fit_visual_statistics(cache, legal, train_video_ids):
    selected = np.unique(cache["indices"][legal][cache["mask"][legal]])
    if not len(selected):
        raise ValueError("No legal training center has visual support")
    train = set(train_video_ids)
    if any(cache["rows"][int(i)]["video_id"] not in train for i in selected):
        raise ValueError("Held-out image entered visual normalization")
    values = cache["features"][selected].astype(np.float64)
    mean, scale = values.mean(axis=0), values.std(axis=0, ddof=0)
    scale[scale < CONFIG["normalization_epsilon"]] = 1.
    return dict(mean=mean.tolist(), scale=scale.tolist(), unique_training_frames=len(selected),
                frame_indices=selected.tolist(), frame_membership_sha256=digest_rows(selected.tolist()),
                statistic_scope="Unique real frames referenced by legal training centers only",
                delta_unit_seconds=.04, image_encoder_frozen=True)


class VisualRows:
    """Gather unique frame embeddings only for the current active batch."""
    def __init__(self, x, cache, stats, device):
        import torch
        self.x = x
        normalized = ((cache["features"].astype(np.float64) - np.asarray(stats["mean"])) /
                      np.asarray(stats["scale"])).astype(np.float32)
        if not np.isfinite(normalized).all():
            raise ValueError("Nonfinite normalized frozen embeddings")
        self.frames = torch.from_numpy(normalized).to(device)
        self.indices = torch.as_tensor(cache["indices"], dtype=torch.long, device=device)
        self.mask = torch.as_tensor(cache["mask"], device=device)
        self.delta = torch.as_tensor(cache["delta"], dtype=torch.float32, device=device)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, rows):
        import torch
        ids, visible = self.indices[rows], self.mask[rows]
        # A missing slot must not gather arbitrary global row zero, which can
        # belong to an outer held-out source even though it would be masked.
        unique, inverse = torch.unique(ids[visible], sorted=True, return_inverse=True)
        local = torch.zeros_like(ids)
        local[visible] = inverse
        frames = self.frames[unique] if len(unique) else self.frames.new_zeros((1, 576))
        return self.x[rows], frames, local, visible, self.delta[rows]


def static_source_paths(dataset=DATASET):
    paths = [Path(__file__), EXP / "protocol_v001.json", OLD / "code/train_dense_context.py",
             OLD / "protocol_v001.json", dataset / "manifest.json",
             ROOT / "experiments/20261102_research_foundation/data/development_videos.json"]
    amendment = EXP / "execution_amendment_v001.json"
    if amendment.is_file():
        paths.append(amendment)
    paths.extend(LOCAL.glob("local_visual_v001/*.py"))
    for package in ("dense_context_v001", "event_decision_v001", "event_window_v001", "event_union_v001"):
        paths.extend((RUNTIME / "participant" / package).glob("*.py"))
    for fold in range(10):
        paths.extend(OLD / f"runs/lofo_v001/folds/{fold:02d}" / name
                     for name in ("held_rows.npy", "held_out_probabilities.npy"))
    return sorted(set(paths))


def source_paths(dataset, cache):
    return sorted(set(static_source_paths(dataset) + [cache["manifest_path"]] + list(cache["paths"].values())))


def prepare_plan(dataset, cache_path, device, deterministic=True):
    old, t_class, tv_class, _, _ = runtime_modules()
    manifest, index, windows, supervision, folds, allowed = old.load_dataset(dataset)
    cache = load_visual_cache(cache_path, index)
    plans = []
    for fold in folds:
        bags, background, legal = old.membership(supervision, fold)
        visual = fit_visual_statistics(cache, legal, fold["train_video_ids"])
        plans.append(dict(fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
            train_video_ids=fold["train_video_ids"], held_out_video_ids=fold["held_out_video_ids"],
            training_events=len(bags), training_background_rows=len(background),
            normalization_rows=len(legal), normalization_membership_sha256=digest_rows(legal),
            visual_normalization_unique_frames=visual["unique_training_frames"],
            visual_frame_membership_sha256=visual["frame_membership_sha256"],
            optimizer_steps=80*math.ceil(len(bags)/64)))
    return dict(schema="local_visual_paired_training.v1", prepared=True,
        created_utc=datetime.now(timezone.utc).isoformat(), configuration=CONFIG, device=device,
        deterministic=deterministic,
        parameters={"T": sum(p.numel() for p in t_class().parameters()),
                    "TV": sum(p.numel() for p in tv_class().parameters())},
        dataset=relative(dataset), visual_cache=relative(Path(cache_path)), folds=plans,
        candidates=len(index), videos=len(allowed), fits_planned=20,
        source_sha256={relative(p): sha(p) for p in source_paths(dataset, cache)},
        original_dataset_manifest_sha256=sha(dataset / "manifest.json"),
        visual_feature_manifest_sha256=sha(cache["manifest_path"]),
        objective="Unchanged original event MIL plus other-contact exclusion, event/background weights 0.5 each",
        no_upstream_event_scores_as_input=True, image_model_forwards=0,
        training_fits=0, scoring_runs=0, public15_used=False, protected33_used=False)


def configure_torch(device, deterministic=True):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; no silent device fallback")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(deterministic)


def sync(device):
    if device == "cuda":
        import torch
        torch.cuda.synchronize()


def fit_fold(arm, sequence, summary, windows, supervision, fold, cache, out, device, runtime):
    import torch
    old, t_class, tv_class, normalization, trajectory_features = runtime
    out.mkdir(parents=True, exist_ok=False)
    bags, background, legal = old.membership(supervision, fold)
    norm = dict(sequence=normalization.fit_statistics(sequence[legal], "tcn"),
                summary=trajectory_features.fit_statistics(summary[legal]))
    x = torch.from_numpy(normalization.transform(sequence, norm["sequence"], "tcn")).to(device)
    z = torch.from_numpy(trajectory_features.transform(summary, norm["summary"])).to(device)
    visual = fit_visual_statistics(cache, legal, fold["train_video_ids"]) if arm == "TV" else None
    if visual is not None:
        norm["visual"] = visual
        x = VisualRows(x, cache, visual, device)
    save(out / "normalization.json", norm)
    save(out / "membership.json", dict(fold=fold, normalization_rows=legal,
        normalization_membership_sha256=digest_rows(legal),
        visual_frame_indices=None if visual is None else visual["frame_indices"]))
    torch.manual_seed(CONFIG["seed"])
    rng = np.random.default_rng(CONFIG["seed"])
    model = (t_class if arm == "T" else tv_class)().to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    batches, encoded = math.ceil(len(bags)/64), 0
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(device)
    tick = time.perf_counter()
    with (out / "epochs.jsonl").open("x", encoding="utf-8") as log:
        for epoch in range(1, 81):
            started = time.perf_counter()
            order = rng.permutation(len(bags))
            bg_batches = np.array_split(rng.permutation(background), batches)
            sums = defaultdict(float)
            for batch, start in enumerate(range(0, len(bags), 64)):
                selected = [bags[i] for i in order[start:start+64]]
                optimizer.zero_grad(set_to_none=True)
                loss, metrics = old.batch_losses(model, x, z, windows, selected, bg_batches[batch].tolist())
                if not torch.isfinite(loss):
                    raise ValueError("Nonfinite paired training loss")
                loss.backward()
                optimizer.step()
                for name, weight in (("event_mil", "events"), ("other_contact", "events"),
                                     ("background_ce", "background")):
                    sums[name] += metrics[name]*metrics[weight]
                encoded += metrics["encoded_rows"]
            sync(device)
            log.write(json.dumps(dict(epoch=epoch, event_mil=sums["event_mil"]/len(bags),
                other_contact=sums["other_contact"]/len(bags),
                background_ce=sums["background_ce"]/len(background),
                optimizer_steps=epoch*batches, epoch_seconds=time.perf_counter()-started))+"\n")
            log.flush()
            if epoch % 20 == 0:
                print(f"{arm} fold {fold['fold_id']} epoch {epoch}/80, {time.perf_counter()-tick:.1f}s", flush=True)
    sync(device)
    fit_seconds = time.perf_counter()-tick
    model.eval()
    held = np.asarray(fold["held_out_rows"], dtype=np.int64)
    local = {int(i): j for j, i in enumerate(held)}
    with torch.inference_mode():
        sync(device)
        started = time.perf_counter()
        embeddings = torch.cat([model.encode(x[held[s:s+512]], z[held[s:s+512]])
                                for s in range(0, len(held), 512)])
        logits_t = model.candidate_logits(embeddings,
            [[local[j] for j in windows[int(i)]["member_rows"]] for i in held],
            [local[int(i)] for i in held])
        probabilities = torch.softmax(logits_t, -1).cpu().numpy()
        logits = logits_t.cpu().numpy()
        sync(device)
        inference_seconds = time.perf_counter()-started
    peak = (dict(allocated_bytes=torch.cuda.max_memory_allocated(), reserved_bytes=torch.cuda.max_memory_reserved())
            if device == "cuda" else None)
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    checkpoint_metadata = dict(classes=["table_contact", "racket_hit", "background"],
        architecture=type(model).__name__, arm=arm, seed=CONFIG["seed"], epoch=80,
        held_out_family=fold["held_out_family"], device=device)
    torch.save(dict(model_state_dict=state, **checkpoint_metadata), out / "model.pt")
    state_manifest = export_numpy_state(state, checkpoint_metadata, out)
    np.save(out / "held_rows.npy", held)
    np.save(out / "held_out_probabilities.npy", probabilities)
    np.save(out / "held_out_logits.npy", logits)
    result = dict(arm=arm, fold_id=fold["fold_id"], held_out_family=fold["held_out_family"],
        epochs=80, seed=CONFIG["seed"], device=device, training_events=len(bags),
        training_background_rows=len(background), optimizer_steps=80*batches,
        fit_seconds=fit_seconds, held_out_model_seconds=inference_seconds,
        encoded_training_rows_across_batches=encoded, held_out_rows=len(held),
        parameters=sum(p.numel() for p in model.parameters()), peak_cuda_memory=peak,
        model_sha256=sha(out / "model.pt"), normalization_sha256=sha(out / "normalization.json"),
        model_state_npz_sha256=state_manifest["archive"]["sha256"],
        model_state_manifest_sha256=sha(out / "model_state_manifest.json"),
        membership_sha256=sha(out / "membership.json"))
    if arm == "T":
        old_dir = OLD / f"runs/lofo_v001/folds/{fold['fold_id']:02d}"
        previous = np.load(old_dir / "held_out_probabilities.npy", allow_pickle=False)
        old_held = np.load(old_dir / "held_rows.npy", allow_pickle=False)
        if not np.array_equal(held, old_held):
            raise ValueError("Historical dense held-out membership differs")
        result["historical_cpu_probability_diagnostic"] = dict(
            max_absolute_difference=float(np.max(np.abs(previous-probabilities))),
            argmax_changed=int(np.sum(previous.argmax(1) != probabilities.argmax(1))),
            bitwise_equal=bool(np.array_equal(previous, probabilities)),
            interpretation="Same-device T is the paired control; historical CPU differences are reported, not hidden")
    save(out / "fit_result.json", result)
    return held, logits, probabilities, result


def synthetic_checks(device="cpu"):
    import torch
    runtime = runtime_modules()
    old, t_class, tv_class, _, _ = runtime
    torch.manual_seed(20261103)
    t = t_class().to(device)
    rng_t = torch.random.get_rng_state().clone()
    torch.manual_seed(20261103)
    tv = tv_class().to(device)
    rng_tv = torch.random.get_rng_state().clone()
    assert torch.equal(rng_t, rng_tv), "Extra model initialization changed RNG"
    for key, value in t.state_dict().items():
        target = tv.state_dict()[key]
        if key == "project.weight": target = target[:, :23]
        assert torch.equal(value, target), key
    assert torch.count_nonzero(tv.project.weight[:, 23:]) == 0
    assert sum(p.numel() for p in t.parameters()) == 31651
    assert sum(p.numel() for p in tv.parameters()) == 41459
    seq, summ = torch.randn(6, 15, 23, device=device), torch.randn(6, 44, device=device)
    frames = torch.randn(9, 576, device=device)
    ids = torch.arange(90, device=device).reshape(6, 15) % 9
    mask = torch.ones((6, 15), dtype=torch.bool, device=device)
    mask[0, :4] = False
    dt = (.04*torch.arange(-7, 8, device=device)).repeat(6, 1)
    inputs = (seq, frames, ids, mask, dt)
    members, centers = [[0, 1, 2]]*3+[[3, 4, 5]]*3, list(range(6))
    a = t(seq, summ, members, centers)
    b = tv(inputs, summ, members, centers)
    assert torch.equal(a, b), "Zero visual input weights changed initial paired outputs"
    if device == "cpu":
        logits = torch.randn(6, 3, dtype=torch.float64, requires_grad=True)
        copied = logits.detach().clone().requires_grad_()
        original = sum(old.event_loss_terms(logits, [[0, 1], [3, 4, 5]], [0, 1])).mean()
        moved = sum(device_event_loss_terms(copied, [[0, 1], [3, 4, 5]], [0, 1])).mean()
        original.backward(); moved.backward()
        assert torch.equal(original, moved) and torch.equal(logits.grad, copied.grad)
    old.event_loss_terms = device_event_loss_terms
    logits = b
    loss = sum(device_event_loss_terms(logits, [[0, 1], [3, 4, 5]], [0, 1])).mean()
    loss.backward()
    assert torch.isfinite(tv.project.weight.grad).all()
    assert torch.count_nonzero(tv.project.weight.grad[:, 23:]) > 0
    # With nonzero visual weights, changing invisible embeddings/deltas is inert.
    with torch.no_grad():
        tv.project.weight[:, 23:].fill_(.01)
    missing = torch.zeros_like(mask)
    first = tv.encode((seq, frames, ids, missing, dt), summ)
    second = tv.encode((seq, frames*100+50, ids, missing, dt*100), summ)
    assert torch.equal(first, second)
    cache = dict(features=np.arange(8*576, dtype=np.float32).reshape(8, 576),
                 indices=np.array([[0, 1, 1], [1, 2, 3], [4, 5, 6]]),
                 mask=np.ones((3, 3), bool), rows=[dict(video_id="train" if i < 4 else "held") for i in range(8)])
    stats = fit_visual_statistics(cache, [0, 1], ["train"])
    assert stats["frame_indices"] == [0, 1, 2, 3]
    changed = dict(cache, features=cache["features"].copy())
    changed["features"][4:] = -999
    assert stats == fit_visual_statistics(changed, [0, 1], ["train"])
    rejected = False
    try: fit_visual_statistics(cache, [0, 2], ["train"])
    except ValueError: rejected = True
    assert rejected
    gather_cache = dict(features=cache["features"], indices=np.array([[-1, 2, 2]]),
                        mask=np.array([[False, True, True]]), delta=np.zeros((1, 3), np.float32))
    gather_stats = dict(mean=[0.]*576, scale=[1.]*576)
    gathered = VisualRows(torch.zeros(1, 3, 23, device=device), gather_cache, gather_stats, device)[[0]]
    assert torch.equal(gathered[1], torch.from_numpy(cache["features"][[2]]).to(device))
    gather_cache.update(indices=np.full((1, 3), -1), mask=np.zeros((1, 3), bool))
    empty = VisualRows(torch.zeros(1, 3, 23, device=device), gather_cache, gather_stats, device)[[0]]
    assert empty[1].shape == (1, 576) and torch.count_nonzero(empty[1]) == 0
    return dict(passed=True, device=device, parameters=dict(T=31651, TV=41459),
        checks=dict(initial_output_exact=True, paired_rng_exact=True, original_parameters_exact=True,
            frozen_loss_value_and_gradient_equal_cpu=device == "cpu", added_channel_gradients_finite_nonzero=True,
            missing_features_and_deltas_inert=True, training_frame_deduplication=True,
            held_frames_do_not_affect_statistics=True, held_frame_leak_rejected=True,
            missing_slots_never_gather_arbitrary_held_frames=True),
        real_training_fits=0, real_scoring_runs=0, image_encoder_forwards=0,
        source_sha256={relative(Path(__file__)): sha(Path(__file__)),
            relative(LOCAL / "local_visual_v001/model.py"): sha(LOCAL / "local_visual_v001/model.py")})


def execute(args):
    import torch
    plan = read(args.prepared_plan)
    deterministic = not args.fast_cuda
    if (plan["configuration"] != CONFIG or plan["device"] != args.device or
            plan["deterministic"] != deterministic):
        raise ValueError("Prepared configuration/device/determinism differs")
    if torch.are_deterministic_algorithms_enabled() != deterministic:
        raise ValueError("Actual PyTorch determinism differs from the frozen execution plan")
    for name, expected in plan["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise ValueError("Prepared asset changed: " + name)
    runtime = runtime_modules()
    old = runtime[0]
    old.event_loss_terms = device_event_loss_terms
    manifest, index, windows, supervision, folds, allowed = old.load_dataset(args.dataset)
    cache = load_visual_cache(args.visual_cache, index)
    if sha(args.dataset / "manifest.json") != plan["original_dataset_manifest_sha256"]:
        raise ValueError("Prepared dataset identity differs")
    if sha(cache["manifest_path"]) != plan["visual_feature_manifest_sha256"]:
        raise ValueError("Prepared visual cache identity differs")
    with np.load(args.dataset / "features.npz", allow_pickle=False) as archive:
        sequence, summary = archive["sequence"], archive["summary"]
    save(args.output / "training_plan.json", plan)
    save(args.output / "effective_configuration.json", dict(**CONFIG, device=args.device,
        deterministic=deterministic))
    save(args.output / "environment.json", dict(torch=torch.__version__, python=sys.version,
        numpy=np.__version__, device=args.device,
        gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
        cublas_workspace_config=os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        deterministic=torch.are_deterministic_algorithms_enabled()))
    scores = {arm: np.full((len(index), 3), np.nan, dtype=np.float32) for arm in CONFIG["arms"]}
    logits = {arm: np.full_like(value, np.nan) for arm, value in scores.items()}
    seen = {arm: np.zeros(len(index), np.int32) for arm in CONFIG["arms"]}
    fits = []
    for fold in folds:
        for arm in CONFIG["arms"]:
            out = args.output / arm / "folds" / f"{fold['fold_id']:02d}"
            held, raw, probabilities, receipt = fit_fold(arm, sequence, summary, windows, supervision,
                                                        fold, cache, out, args.device, runtime)
            scores[arm][held], logits[arm][held] = probabilities, raw
            seen[arm][held] += 1
            fits.append(receipt)
            status = read(args.output / "run_status.json")
            status.update(fits_completed=len(fits), completed_epochs=80*len(fits))
            save(args.output / "run_status.json", status)
            print(json.dumps(dict(arm=arm, fold=fold["fold_id"], fit_seconds=receipt["fit_seconds"])), flush=True)
    for arm in CONFIG["arms"]:
        if not np.all(seen[arm] == 1) or not np.isfinite(scores[arm]).all():
            raise ValueError("Incomplete source-held-out predictions")
        np.save(args.output / arm / "oof_probabilities.npy", scores[arm])
        np.save(args.output / arm / "oof_logits.npy", logits[arm])
    save(args.output / "report.json", dict(schema="local_visual_paired_fit.v1", fits=fits,
        prepared_plan_sha256=sha(args.prepared_plan), training_fits=20, completed_epochs=1600,
        device=args.device, deterministic=deterministic, scoring_runs=0, image_encoder_forwards=0, public15_used=False,
        protected33_used=False, full_chain_evaluation_pending=True,
        output_sha256={arm: sha(args.output / arm / "oof_probabilities.npy") for arm in CONFIG["arms"]}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--check-semantics", action="store_true")
    action.add_argument("--prepare-plan", action="store_true")
    action.add_argument("--execute", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--visual-cache", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepared-plan", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fast-cuda", action="store_true",
                        help="Use nondeterministic CUDA algorithms for both paired arms; requires --device cuda")
    args = parser.parse_args()
    if args.fast_cuda and args.device != "cuda":
        parser.error("--fast-cuda requires --device cuda")
    if args.output.exists():
        raise FileExistsError("Preserve existing output; choose a fresh path")
    if args.device == "cuda":
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    configure_torch(args.device, deterministic=not args.fast_cuda)
    if args.check_semantics:
        result = synthetic_checks(args.device)
        save(args.output, result)
        print(json.dumps(result), flush=True)
        return 0
    if args.visual_cache is None:
        parser.error("--visual-cache is required")
    if args.prepare_plan:
        result = prepare_plan(args.dataset.resolve(), args.visual_cache.resolve(), args.device,
                              deterministic=not args.fast_cuda)
        save(args.output, result)
        print(json.dumps(dict(prepared=True, fits_planned=20, device=args.device,
                              deterministic=not args.fast_cuda,
                              parameters=result["parameters"])), flush=True)
        return 0
    if args.prepared_plan is None:
        parser.error("--execute requires --prepared-plan")
    args.output.mkdir(parents=True, exist_ok=False)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
        completed=False, exit_code=None, fits_completed=0, device=args.device,
        deterministic=not args.fast_cuda,
        scoring_runs=0, image_encoder_forwards=0, protected33_used=False, public15_used=False)
    save(args.output / "run_status.json", status)
    (args.output / "pid.txt").write_text(str(os.getpid())+"\n", encoding="ascii")
    started, exit_code = time.perf_counter(), 1
    with (args.output / "console.log").open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(Tee(sys.stdout, log)), contextlib.redirect_stderr(Tee(sys.stderr, log)):
            try:
                execute(args)
                exit_code = 0
            except BaseException:
                traceback.print_exc()
            finally:
                status = read(args.output / "run_status.json")
                status.update(completed=exit_code == 0, exit_code=exit_code,
                    ended_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-started)
                save(args.output / "run_status.json", status)
                (args.output / "exit_code.txt").write_text(str(exit_code)+"\n", encoding="ascii")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
