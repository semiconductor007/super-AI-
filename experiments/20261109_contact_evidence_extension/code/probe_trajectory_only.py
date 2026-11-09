"""Check whether trajectory shape can recognize the target misses without old logits."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn

EXP = Path(__file__).resolve().parents[1]
PREVIOUS = EXP.parent / "20261109_hierarchical_contact"
sys.path.insert(0, str(PREVIOUS / "code"))
from fit_hierarchy import TRAINING, batch_loss, original, pack_events


def fit_fold(fold, data, raw):
    _, _, index, windows, supervision, _, _, _ = data
    groups, background, legal = original.membership("dense", index, windows, supervision, fold)
    center = raw[legal].mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = raw[legal].std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1
    features = torch.from_numpy((raw - center) / scale)
    anchor = torch.zeros((len(index), 3))
    torch.manual_seed(TRAINING["seed"])
    rng = np.random.default_rng(TRAINING["seed"])
    head = nn.Sequential(nn.Linear(raw.shape[1], 32), nn.SiLU(), nn.Linear(32, 3))
    optimizer = torch.optim.AdamW(head.parameters(), lr=TRAINING["learning_rate"], weight_decay=TRAINING["weight_decay"])
    batch_size = TRAINING["event_batch_size"]
    batches = (len(groups) + batch_size - 1) // batch_size
    for _ in range(TRAINING["epochs"]):
        order = rng.permutation(len(groups))
        negatives = [np.array_split(rng.permutation(background[v]), batches) for v in original.VIEWS]
        for i, offset in enumerate(range(0, len(groups), batch_size)):
            selected = [groups[j] for j in order[offset:offset + batch_size]]
            bg = [torch.from_numpy(parts[i]) for parts in negatives]
            optimizer.zero_grad(set_to_none=True)
            loss, _, _ = batch_loss(head, features, anchor, pack_events(selected), bg, len(selected), "flat")
            loss.backward()
            optimizer.step()
    held = [i for i in fold["held_out_rows"] if index[i]["view"] == "augmented"]
    with torch.no_grad():
        logits = head(features[held]).numpy()
    return held, logits


def run(out, feature_path):
    started = datetime.now(timezone.utc).isoformat()
    clock = time.perf_counter()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    dataset = original.EXP / "runs/dataset_v002"
    data = original.load_dataset(dataset, "dense")
    index, supervision, folds = data[2], data[4], data[5]
    receipt = original.read(feature_path.parent / "receipt.json")
    raw = np.load(feature_path, allow_pickle=False)
    if (original.sha(feature_path) != receipt["features_sha256"]
            or original.sha(dataset / "dense/index.jsonl") != receipt["index_sha256"]):
        raise ValueError("Feature provenance mismatch")
    margins = np.full(len(index), np.nan)
    for fold in folds:
        held, logits = fit_fold(fold, data, raw)
        margins[held] = logits[:, 0] - logits[:, 1:].max(axis=1)
        print(f"Fold {fold['fold_id']:02d} complete", flush=True)

    by_video = defaultdict(list)
    for i, row in enumerate(index):
        if row["view"] == "augmented":
            by_video[row["video_id"]].append(i)
    if not np.isfinite(margins[[i for ids in by_video.values() for i in ids]]).all():
        raise ValueError("Incomplete held-out predictions")
    target_path = PREVIOUS / "runs/replay_v001/strict_missed_dense_gate.json"
    cases = [x for x in original.read(target_path) if x["baseline_dense_gate"] == "dense_rejected_background"]
    timeline = EXP.parent / "20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json"
    intervals = {e["event_id"]: e["frame_interval"] for v in original.read(timeline)["clips"] for e in v["events"]}
    target = []
    for case in cases:
        lo, hi = intervals[case["event_id"]]
        rows = [i for i in by_video[case["video_id"]] if lo <= index[i]["native_frame"] <= hi]
        target.append((case["source"], float(margins[rows].max())))
    bg = [i for i in supervision["background_indices"] if index[i]["view"] == "augmented"]
    bg_margins = np.sort(margins[bg])[::-1]
    limits = [("fixed_argmax", 0.0)]
    limits.extend((f"at_most_{pct}pct_background", max(0.0, float(bg_margins[len(bg) * pct // 100])))
                  for pct in (1, 5, 10))
    checks = {}
    for name, threshold in limits:
        passing = Counter(source for source, margin in target if margin > threshold)
        checks[name] = dict(threshold=threshold, target_events=sum(passing.values()), target_sources=dict(passing),
                            certified_background_rows=int((bg_margins > threshold).sum()))
    result = dict(protocol="probe_v001", started_utc=started, ended_utc=datetime.now(timezone.utc).isoformat(),
                  seconds=time.perf_counter() - clock, exit_code=0, training_runs=len(folds),
                  training=TRAINING, held_candidates=sum(map(len, by_video.values())),
                  target_events=len(target), certified_background_rows=len(bg), checks=checks,
                  features_sha256=receipt["features_sha256"], target_sha256=original.sha(target_path),
                  protocol_sha256=original.sha(EXP / "probe_v001.json"),
                  code_sha256=original.sha(Path(__file__)),
                  protected33_used=False, public15_used=False, external130_used=False)
    out.mkdir(parents=True, exist_ok=False)
    np.save(out / "held_touch_margins.npy", margins, allow_pickle=False)
    original.save(out / "run_status.json", result)
    print(checks, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.output, args.features)
