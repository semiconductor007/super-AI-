"""Attach native-time context to the existing development-121 dense inventory."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys
import time

import numpy as np

from trajectory_context import FEATURE_NAMES, features

EXP = Path(__file__).resolve().parents[1]
CHANNEL = EXP.parent / "20261108_channel_event_adaptation"
sys.path.insert(0, str(CHANNEL / "code"))
import build_dataset as original


def build(output):
    started = time.perf_counter()
    dataset = CHANNEL / "runs/dataset_v002"
    index_path = dataset / "dense/index.jsonl"
    allowed = set(original.read(original.POLICY)["video_ids"])
    inventory = original.lines(index_path)
    replay = original.module("frozen_replay_locations", original.REPLAY_HELPER)
    helper = original.module("frozen_inventory_helper", original.BAG_HELPER)
    select = original.module("frozen_channel_selector", replay.SELECTOR).replace_observations
    runtime = original.RESERVOIR / "runtime"
    paths = (runtime / "videos.json", runtime / "observations.jsonl",
             replay.PROBE / "native_frame_channels.jsonl", replay.RUN / "replacements.json")
    provenance = original.read(dataset / "view_provenance.json")
    hashes = {original.relative(p): original.sha(p) for p in paths}
    if (any(provenance["input_sha256"][p] != sha for p, sha in hashes.items())
            or provenance["source_sha256"][original.relative(replay.SELECTOR)] != original.sha(replay.SELECTOR)):
        raise ValueError("Frozen observation provenance has changed")
    videos = {r["clip_id"]: r for r in original.read(paths[0])["clips"]}
    observations = helper.grouped_rows(paths[1], allowed)
    channels = helper.grouped_rows(paths[2], allowed)
    replacements = {r["video_id"]: r for r in original.read(paths[3])}
    grouped = defaultdict(list)
    for i, row in enumerate(inventory):
        if row["row_index"] != i or row["video_id"] not in allowed or row["view"] not in original.VIEWS:
            raise ValueError("Unexpected row in frozen dense inventory")
        grouped[row["video_id"], row["view"]].append(row)
    if len(allowed) != 121 or any(set(source) != allowed for source in (videos, observations, channels, replacements)):
        raise ValueError("Expected observation inputs for exactly the 121 development clips")

    result = np.zeros((len(inventory), len(FEATURE_NAMES)), dtype=np.float32)
    feature_seconds = 0.0
    for vid in sorted(allowed):
        video = videos[vid]
        augmented, receipt = select(video, observations[vid], channels[vid])
        if receipt != replacements[vid]:
            raise ValueError(f"Frozen observation selection changed for {vid}")
        for view, stream in zip(original.VIEWS, (observations[vid], augmented)):
            candidates = grouped[vid, view]
            detections = {r["native_frame"]: dict(r["detection"], input_frame=r["input_frame"])
                          for r in stream if not r["center_is_padding"] and r["detection"] is not None}
            for row in candidates:
                frame = row["native_frame"]
                if detections[frame] != row["center_observation"] or video["pts_seconds"][frame] != row["native_pts_seconds"]:
                    raise ValueError(f"Candidate/observation mismatch: {row['candidate_id']}")
            before = time.perf_counter()
            result[[r["row_index"] for r in candidates]] = features(video, stream, candidates)
            feature_seconds += time.perf_counter() - before
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite trajectory feature")
    output.mkdir(parents=True, exist_ok=False)
    array = output / "features.npy"
    np.save(array, result, allow_pickle=False)
    receipt = dict(index_sha256=original.sha(index_path), features_sha256=original.sha(array),
                   feature_names=FEATURE_NAMES, videos=len(allowed), rows=len(inventory),
                   rows_by_view={view: sum(len(grouped[v, view]) for v in allowed) for view in original.VIEWS},
                   clips_without_candidates=[v for v in sorted(allowed) if not any(grouped[v, view] for view in original.VIEWS)],
                   nonzero_by_feature=(result != 0).sum(axis=0).tolist(), inputs_sha256=hashes,
                   feature_source_sha256=original.sha(Path(__file__).with_name("trajectory_context.py")),
                   protected33_used=False, public15_used=False, external130_used=False,
                   feature_seconds=feature_seconds, seconds=time.perf_counter() - started)
    original.save(output / "receipt.json", receipt)
    print(receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
