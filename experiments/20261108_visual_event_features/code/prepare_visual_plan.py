"""Seal the unchanged dense121 visual extraction plan, without video decoding."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE = EXP / "versions/v001/participant/pingpang/participant"
sys.path.insert(0, str(PACKAGE))
from local_visual_v001.sampling import OFFSETS, MAX_ERROR, MAX_GAP, nearest_slot, roi_xyxy

DENSE = ROOT / "experiments/20261105_coverage_aware_events/runs/dataset_v001"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
FOUNDATION = ROOT / "experiments/20261102_research_foundation"
SERVER_ROOT = "/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/research_foundation/input/native121"
WEIGHT_SHA = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def asset(path):
    path = Path(path)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=sha(path), bytes=path.stat().st_size)


def save(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def build(output):
    if output.exists():
        raise FileExistsError("Use a new plan output directory")
    paths = dict(dense_index=DENSE / "index.jsonl", trajectory_features=DENSE / "features.npz",
        supervision=DENSE / "supervision.json", folds=DENSE / "folds.json",
        videos=RESERVOIR / "runtime/videos.json", groups=RESERVOIR / "metadata/video_groups.json",
        allowed=FOUNDATION / "data/development_videos.json", native_index=FOUNDATION / "cache/native121/native_index.json",
        weights=EXP / "runs/pretrained_v001/mobilenet_v3_small-047dcff4.pth",
        server_path_evidence=FOUNDATION / "analysis/baseline_server_payload_receipt_v001.json")
    inputs = {key: asset(path) for key, path in paths.items()}
    if inputs["weights"]["sha256"] != WEIGHT_SHA:
        raise ValueError("ImageNet initialization identity differs")
    allowed = set(read(paths["allowed"])["video_ids"])
    videos = {v["clip_id"]: v for v in read(paths["videos"])["clips"]}
    native = {v["clip_id"]: v for v in read(paths["native_index"])["clips"]}
    groups = read(paths["groups"])
    assert len(allowed) == 121 and set(videos) == set(native) == set(groups) == allowed
    index = [json.loads(line) for line in paths["dense_index"].read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(index) == 17028 and [r["row_index"] for r in index] == list(range(len(index)))
    assert len({(r["video_id"], r["native_frame"]) for r in index}) == len(index)
    assert {r["video_id"] for r in index} <= allowed
    folds = read(paths["folds"])["folds"]
    seen = Counter()
    for fold in folds:
        train, held = set(fold["train_video_ids"]), set(fold["held_out_video_ids"])
        assert not train & held and train | held == allowed
        assert held == {v for v in allowed if groups[v] == fold["held_out_family"]}
        seen.update(held)
    assert len(folds) == 10 and set(seen) == allowed and all(n == 1 for n in seen.values())
    with np.load(paths["trajectory_features"], allow_pickle=False) as original:
        assert original["sequence"].shape == (len(index), 15, 23)
        assert original["summary"].shape == (len(index), 44)
    rows, video_rows = [], []
    by_video = {v: [] for v in sorted(allowed)}
    number_by_video = {v: i for i, v in enumerate(sorted(allowed))}
    for candidate in index:
        vid, frame = candidate["video_id"], candidate["native_frame"]
        video, original = videos[vid], native[vid]
        assert all(video[k] == original[k] for k in ("width", "height", "frame_count", "pts_seconds", "media_sha256", "path"))
        assert candidate["candidate_id"] == f"{vid}:{frame}"
        assert candidate["native_pts_seconds"] == video["pts_seconds"][frame]
        assert candidate["camera_family"] == groups[vid]
        obs = candidate["center_observation"]
        assert obs["input_frame"] == frame + 1
        row = dict(feature_index=len(rows), row_index=candidate["row_index"], candidate_id=candidate["candidate_id"],
            video_index=number_by_video[vid], video_id=vid, source_group=groups[vid], native_frame=frame,
            native_pts_seconds=candidate["native_pts_seconds"],
            roi_xyxy=roi_xyxy(video["width"], video["height"], obs["x"], obs["y"]))
        rows.append(row)
        by_video[vid].append(row)
    indices = np.full((len(rows), 15), -1, dtype=np.int32)
    delta = np.zeros((len(rows), 15), dtype=np.float32)
    error = np.zeros((len(rows), 15), dtype=np.float32)
    mask = np.zeros((len(rows), 15), dtype=bool)
    for vid, members in by_video.items():
        video = videos[vid]
        times = [r["native_pts_seconds"] for r in members]
        assert all(b > a for a, b in zip(times, times[1:]))
        for row in members:
            center = row["native_pts_seconds"]
            for slot, offset in enumerate(OFFSETS):
                target = center + offset
                chosen = nearest_slot(times, target, video["pts_seconds"][0], video["pts_seconds"][-1])
                if chosen is not None:
                    destination = row["row_index"]
                    indices[destination, slot] = members[chosen]["feature_index"]
                    delta[destination, slot] = times[chosen] - center
                    error[destination, slot] = times[chosen] - target
                    mask[destination, slot] = True
        video_rows.append(dict(video_id=vid, video_index=number_by_video[vid], source_group=groups[vid],
            path=video["path"], server_path=SERVER_ROOT + "/" + video["path"],
            media_sha256=video["media_sha256"], width=video["width"], height=video["height"],
            frame_count=video["frame_count"], pts_seconds=video["pts_seconds"],
            feature_row_indices=[r["feature_index"] for r in members]))
    assert mask[:, 7].all() and np.array_equal(indices[:, 7], np.arange(len(rows)))
    assert not (indices[~mask] != -1).any() and np.max(np.abs(error[mask])) <= MAX_ERROR + 1e-7
    output.mkdir(parents=True)
    with (output / "rows.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    np.savez_compressed(output / "slots.npz", feature_indices=indices, actual_delta_seconds=delta,
        target_error_seconds=error, mask=mask, target_offsets_seconds=np.asarray(OFFSETS, dtype=np.float64))
    sources = [Path(__file__)] + [PACKAGE / "local_visual_v001" / name
        for name in ("__init__.py", "sampling.py", "encoder.py")]
    code_encoder = EXP / "code/visual_encoder.py"
    if code_encoder.is_file():
        sources.append(code_encoder)
    plan = dict(schema="local_visual_feature_plan.v1", candidate="VFEATURE_DENSE_V001",
        created_utc=datetime.now(timezone.utc).isoformat(), inputs=inputs,
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
        rows=asset(output / "rows.jsonl"), slots=asset(output / "slots.npz"), videos=video_rows,
        counts=dict(videos=len(videos), source_groups=len(set(groups.values())), candidates=len(rows),
            unique_feature_frames=len(rows), slots=int(mask.size), valid_slots=int(mask.sum()),
            source_videos=dict(sorted(Counter(groups.values()).items())),
            source_candidates=dict(sorted(Counter(r["source_group"] for r in rows).items()))),
        encoder=dict(name="torchvision.mobilenet_v3_small", weights_enum="MobileNet_V3_Small_Weights.IMAGENET1K_V1",
            weights_url="https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth", weights_sha256=WEIGHT_SHA,
            frozen_parameters=True, frozen_batchnorm=True, feature_layer="features then global average pool", dimension=576,
            rgb_input_size=[224, 224], resize="PIL BILINEAR direct whole-ROI resize; no center crop",
            normalization_mean=[.485, .456, .406], normalization_std=[.229, .224, .225],
            difference_from_official_transform="Official resize256+center-crop224 replaced by whole-ROI resize224 to preserve context",
            official_model_gflops=0.057, gflops_scope="Published full classifier estimate; not this pipeline's measured speed",
            code_license="BSD-3-Clause", code_license_source="https://github.com/pytorch/vision/blob/v0.16.2/LICENSE",
            weights_terms_source="https://github.com/pytorch/vision/blob/v0.16.2/README.md#models",
            weights_terms_note="Torchvision notes pretrained models may have separate dataset-derived terms; no project-specific legal determination"),
        roi=dict(rule="Square side=min(W,H,max(224,round(0.4H))); floor(center-side/2), clamp entire square into image",
            coordinate_source="Unchanged same-frame ball detector observation; no GT coordinates", padding=False),
        slot_policy=dict(offsets_seconds=list(OFFSETS), maximum_target_error_seconds=MAX_ERROR,
            gap_seconds=MAX_GAP, gap_rule="Target strictly between adjacent feature observations whose gap >0.12 seconds is missing; observed endpoints remain valid",
            scope="Nearest among this video's unique unchanged dense-candidate image frames", tie="earlier native frame within 1e-12 seconds",
            bounds="Original first/last native PTS", missing_index=-1, missing_values=0,
            actual_delta_seconds="Selected frame PTS minus candidate center PTS",
            target_error_seconds="Selected frame PTS minus target PTS", interpolation=False, nominal_fps_used=False),
        server_media=dict(root=SERVER_ROOT, verified_this_turn=False,
            evidence="Existing native121 deployment BASE and payload member paths; execution must recheck each media SHA and full native PTS"),
        feature_cache=dict(filename="features.npz", schema="local_visual_feature_cache.v1",
            arrays=dict(features="float32[N,576]", valid="bool[N]", video_index="int32[N]", frame_id="int64[N]", pts="float64[N]"),
            manifest="feature_manifest.json", row_order="Exactly rows.jsonl feature_index=dense row_index"),
        operations=dict(training_runs=0, model_forwards=0, video_decodes=0, ssh=False, protected33_used=False,
            official_default_changed=False, local_crop_files_written=0))
    save(output / "plan.json", plan)
    return dict(plan=asset(output / "plan.json"), rows=plan["rows"], slots=plan["slots"], counts=plan["counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=EXP / "runs/plan_v001")
    args = parser.parse_args()
    print(json.dumps(build(args.output.resolve()), ensure_ascii=False, indent=2))
