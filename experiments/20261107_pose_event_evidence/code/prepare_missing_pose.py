"""Prepare the 263 uncovered current output frames for frozen-model evaluation.

Candidate selection uses exact pose-cache absence only. CPU decode and RGB
hashing reuse the successful original probe preparation; no labels or models.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / "experiments/20261103_pose_evidence_probe"
DENSE = ROOT / "experiments/20261105_coverage_aware_events/runs/dataset_v001"
NATIVE = ROOT / "experiments/20261102_research_foundation/cache/native121/videos"
DEFAULT_AV_ROOT = Path("C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/event-pilot-deps")
OUTPUT = EXP / "runs/missing_pose_preparation_v001"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def prepare(av_root, log):
    paths = dict(original_manifest=OLD / "data/inputs_v001.json",
        mapping=EXP / "runs/dataset_v001/dense_output_mapping.json",
        dataset_inventory=EXP / "runs/dataset_v001/inventory.json",
        dense_index=DENSE / "index.jsonl", dense_manifest=DENSE / "manifest.json",
        development_ids=ROOT / "experiments/20261102_research_foundation/data/development_videos.json")
    sources = [Path(__file__), OLD / "code/prepare_inputs.py", OLD / "code/pose_probe.py"]
    input_sha = {p.relative_to(ROOT).as_posix(): sha(p) for p in paths.values()}
    source_sha = {p.relative_to(ROOT).as_posix(): sha(p) for p in sources}
    previous = load_module("original_pose_input_helpers", sources[1])
    probe = load_module("original_pose_schema_validation", sources[2])
    original = read(paths["original_manifest"])
    if sha(paths["original_manifest"]) != "68caa3269537b5f8e12cdd69fc4b254735b5538054e0b7ef53a142f1997145d4":
        raise ValueError("Original121 pose manifest changed")
    allowed, protected = set(original["allowed_video_ids"]), set(original["protected_video_ids"])
    if len(allowed) != 121 or len(protected) != 33 or allowed & protected or allowed != set(read(paths["development_ids"])["video_ids"]):
        raise ValueError("Development121/ID-only denylist differs")
    metadata = {v["video_id"]: v for v in original["videos"]}
    if set(metadata) != allowed:
        raise ValueError("Original media list differs")
    mapping = read(paths["mapping"])
    if sha(paths["mapping"]) != read(paths["dataset_inventory"])["output_sha256"]["dense_output_mapping.json"]:
        raise ValueError("Frozen output routing changed")
    if sha(paths["dense_index"]) != read(paths["dense_manifest"])["output_sha256"]["index.jsonl"]:
        raise ValueError("Exact dense candidate identities changed")
    dense = {}
    with paths["dense_index"].open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["video_id"] not in allowed or row["video_id"] in protected:
                raise ValueError("Dense source outside development121")
            key = (row["video_id"], row["native_frame"])
            if key in dense:
                raise ValueError("Duplicate dense native center")
            dense[key] = row
    targets = [r for r in mapping["current_outputs"] if not r["exact_frame_covered"]]
    if len(mapping["current_outputs"]) != 763 or len(targets) != 263:
        raise ValueError("Expected all263 missing frames among763 current outputs")
    original_keys = {(r["video_id"], r["native_frame_id"]) for r in original["candidates"]}
    candidates, target_keys = [], set()
    for item in sorted(targets, key=lambda r: (r["video_id"], r["frame_id"])):
        vid, frame = item["video_id"], item["frame_id"]
        key = (vid, frame)
        if (vid not in allowed or vid in protected or key in original_keys or key in target_keys
                or item["exact_pose_row_index"] is not None):
            raise ValueError("Target is disallowed, duplicate, or already has same-frame pose")
        target_keys.add(key)
        center, video = dense[key], metadata[vid]
        observation = center["center_observation"]
        if (center["native_pts_seconds"] != item["pts_seconds"] or item["pts_seconds"] != video["pts_seconds"][frame]
                or observation["input_frame"] != frame + 1 or center["width"] != video["width"]
                or center["height"] != video["height"] or center["camera_family"] != video["camera_family"]
                or observation["x"] != item["x"] or observation["y"] != item["y"]):
            raise ValueError("Exact target/dense/native image identity differs")
        candidates.append(dict(candidate_id=f"{vid}:{frame}", video_id=vid,
            camera_family=video["camera_family"], media_path=video["media_path"], media_sha256=video["media_sha256"],
            width=video["width"], height=video["height"], native_frame_id=frame,
            pts_seconds=video["pts_seconds"][frame], ball={k: observation[k] for k in ("x", "y", "conf")},
            raw_ball_input_frame_id=frame + 1))
    smoke = previous.select_smoke(candidates)
    smoke_set = set(smoke)
    source_counts = dict(Counter(r["camera_family"] for r in candidates))
    if len(source_counts) != 10 or len(smoke) != 10:
        raise ValueError("Expected missing-frame coverage in all10 source groups")
    selected = defaultdict(dict)
    for row in candidates:
        selected[row["video_id"]][row["native_frame_id"]] = row
    save(OUTPUT / "preparation_plan.json", dict(input_sha256=input_sha, source_sha256=source_sha,
        candidate_count=263, target_video_count=len(selected), manifest_video_count=121,
        target_frame_counts_by_source=source_counts, target_selection="Every current2D output with no exact cached pose; no TP/FP or model decision filter",
        model_use="Evaluation extension with already frozen20 source-held-out models only; no training or normalization refit",
        expected_smoke=10, expected_remaining=253, original_protected_IDs_only=True))

    if not av_root.is_dir():
        raise ValueError("Expected existing PyAV dependency directory")
    sys.path.insert(0, str(av_root))
    import av
    import numpy as np
    dependency = dict(python=sys.version, executable=sys.executable, av_root=str(av_root.resolve()),
        av_version=av.__version__, av_module=str(Path(av.__file__).resolve()),
        numpy_version=np.__version__, numpy_module=str(Path(np.__file__).resolve()))
    decode, total_rgb_bytes = [], 0
    for number, vid in enumerate(sorted(selected), 1):
        video = metadata[vid]
        media = (ROOT / video["media_path"]).resolve()
        if not media.is_relative_to(NATIVE.resolve()) or media.stem != vid or sha(media) != video["media_sha256"]:
            raise ValueError("Native121 media path/hash differs")
        timestamps, hashed = [], 0
        with av.open(str(media)) as container:
            stream = container.streams.video[0]
            stream.thread_count = 2
            for frame_index, frame in enumerate(container.decode(stream)):
                if (frame_index >= video["frame_count"] or (frame.width, frame.height) != (video["width"], video["height"])
                        or frame.pts is None or frame.time_base is None):
                    raise ValueError("Decoded native dimensions/frame count/PTS differ")
                pts = float(frame.pts * frame.time_base)
                if pts != video["pts_seconds"][frame_index]:
                    raise ValueError("Decoded native PTS changed")
                timestamps.append(pts)
                if frame_index in selected[vid]:
                    rgb = frame.to_ndarray(format="rgb24")
                    if rgb.dtype != np.uint8 or rgb.shape != (video["height"], video["width"], 3):
                        raise ValueError("RGB24 shape/dtype differs")
                    raw = rgb.tobytes(order="C")
                    selected[vid][frame_index]["rgb_sha256"] = hashlib.sha256(raw).hexdigest()
                    total_rgb_bytes += len(raw)
                    hashed += 1
        if timestamps != video["pts_seconds"] or hashed != len(selected[vid]) or sha(media) != video["media_sha256"]:
            raise ValueError("Incomplete target decode or media changed")
        decode.append(dict(video_id=vid, decoded_frames=len(timestamps), selected_frames=hashed,
                           frame_count_exact=True, all_pts_exact=True, media_sha256=video["media_sha256"]))
        if number % 20 == 0 or number == len(selected):
            log(dict(decoded_target_videos=number, total_target_videos=len(selected),
                     hashed_candidates=sum(r["selected_frames"] for r in decode)))
    manifest = {k: original[k] for k in ("schema", "video_count", "camera_family_count", "allowed_video_ids",
        "protected_video_ids", "path_base", "rgb_hash_spec", "native_frame_policy", "ball_source_policy", "smoke_selection", "videos")}
    manifest.update(candidate_count=263, smoke_candidate_ids=smoke,
                    remaining_candidate_ids=[r["candidate_id"] for r in candidates if r["candidate_id"] not in smoke_set],
                    candidates=candidates)
    probe.validate_manifest(manifest, expected_count=263, expected_smoke=10, expected_videos=121)
    if input_sha != {p.relative_to(ROOT).as_posix(): sha(p) for p in paths.values()}:
        raise ValueError("Preparation input changed")
    manifest_path = OUTPUT / "inputs_v001.json"
    save(manifest_path, manifest)
    if read(manifest_path) != manifest:
        raise ValueError("Manifest JSON roundtrip differs")
    save(OUTPUT / "decode_receipt.json", dict(dependencies=dependency, decode=decode,
        decoded_frames=sum(r["decoded_frames"] for r in decode), RGB_bytes_hashed=total_rgb_bytes,
        stored_images=0, retained_manifest_videos=121, target_videos=len(selected),
        unneeded_videos_not_decoded=sorted(allowed - set(selected))))
    report = dict(schema="missing_pose_preparation.v1", completed=True,
        command=[sys.executable, *sys.argv], input_sha256=input_sha, source_sha256=source_sha,
        manifest_path=manifest_path.relative_to(ROOT).as_posix(), manifest_sha256=sha(manifest_path),
        output_sha256={name: sha(OUTPUT / name) for name in ("inputs_v001.json", "decode_receipt.json", "preparation_plan.json")},
        candidate_count=263, target_video_count=len(selected), manifest_video_count=121, source_count=len(source_counts),
        target_frames_by_source=source_counts, smoke_count=len(smoke), remaining_count=263 - len(smoke),
        exact_new_frame_identities=True, target_selection_has_no_labels=True,
        old921_candidates_untouched=True, frozen20_model_evaluation_only=True, normalization_refit=False,
        original_manifest_video_records_preserved=manifest["videos"] == original["videos"],
        decoded_frames=sum(r["decoded_frames"] for r in decode), dependencies=dependency,
        model_forwards=0, training_runs=0, scoring_runs=0, server_connections=0, protected_payload_records_read=0,
        limitations=["CPU decode/hash only; no new pose output yet.",
                     "Server must validate exact native frame/PTS/RGB identities before inference.",
                     "All263 newly measured frames are held-out inference coverage extension only, never retraining or normalizer fitting."])
    save(OUTPUT / "receipt.json", report)
    save(EXP / "analysis/missing_pose_preparation_v001.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--av-root", type=Path, default=DEFAULT_AV_ROOT)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=[sys.executable, *sys.argv],
                  completed=False, exit_code=1, model_forwards=0, training_runs=0, scoring_runs=0, server_connections=0)
    def log(value):
        line = json.dumps(value, ensure_ascii=False)
        with (OUTPUT / "console.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        print(line, flush=True)
    try:
        report = prepare(args.av_root, log)
        status.update(completed=True, exit_code=0, manifest_sha256=report["manifest_sha256"])
        log({k: report[k] for k in ("completed", "candidate_count", "target_video_count", "source_count", "smoke_count", "remaining_count", "decoded_frames", "manifest_sha256")})
    except Exception:
        status["error"] = traceback.format_exc()
        (OUTPUT / "stderr.log").write_text(status["error"], encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - started)
        save(OUTPUT / "run_status.json", status)
        (OUTPUT / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
