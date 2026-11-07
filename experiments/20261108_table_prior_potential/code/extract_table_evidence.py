"""Extract only development-121 table GT as an oracle geometry condition.

No ball/event labels, model training, inference, event scoring, or video decoding.
All raw and derived GT lives under the local run directory, never analysis/.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
import traceback
import zipfile


ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
DEFAULT_RUN = EXP / "runs/table_evidence_v001"
DEFAULT_SUMMARY = EXP / "analysis/table_evidence_v001.json"
WHITELIST = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
RUNTIME = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
ARCHIVE = ROOT / "官方乒乓球数据_20261011/01_官方原版训练集_154段.zip"
ARCHIVE_RECORD = ROOT / "官方乒乓球数据_20261011/文件清单.json"
OLD_TABLE_CODE = ROOT / "experiments/20261002_table_roi/code/train_table.py"
TARGETS = (0.0, 0.48, 0.96)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(1024 * 1024), b""):
            h.update(data)
    return h.hexdigest()


def relative(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value, pretty=True):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                    indent=2 if pretty else None) + "\n", encoding="utf-8")


def file_ref(path):
    return {"path": relative(path), "sha256": sha(path), "bytes": Path(path).stat().st_size}


def closest_frame(pts, target):
    """Nearest native PTS; numerical ties within 1e-12 seconds use earlier frame."""
    errors = [abs(p - target) for p in pts]
    minimum = min(errors)
    return next(i for i, e in enumerate(errors) if e <= minimum + 1e-12)


def consecutive_intervals(frame_ids):
    intervals = []
    for frame in frame_ids:
        if intervals and frame == intervals[-1][1] + 1:
            intervals[-1][1] = frame
        else:
            intervals.append([frame, frame])
    return intervals


def table_frame(frame, pts, width, height):
    tables = [a for a in frame["annotations"] if a.get("label") == "table"]
    boxes = []
    for table in tables:
        require(isinstance(table.get("bbox_xyxy"), list), "Invalid table bbox list")
        boxes.extend(table["bbox_xyxy"])
    valid = []
    invalid_indices = []
    out_of_bounds = []
    boundary_touch = []
    for i, box in enumerate(boxes):
        good = (isinstance(box, list) and len(box) == 4
                and all(isinstance(v, (float, int)) and not isinstance(v, bool)
                        and math.isfinite(v) for v in box)
                and box[2] > box[0] and box[3] > box[1])
        if not good:
            invalid_indices.append(i)
            continue
        valid.append(box)
        if box[0] < 0 or box[1] < 0 or box[2] > width or box[3] > height:
            out_of_bounds.append(i)
        if box[0] <= 0 or box[1] <= 0 or box[2] >= width or box[3] >= height:
            boundary_touch.append(i)
    status = ("missing" if not boxes else "multiple" if len(boxes) > 1
              else "invalid" if invalid_indices or out_of_bounds else "single_valid")
    return {
        "frame_id": frame["frame_id"], "pts_seconds": pts, "boxes": boxes,
        "valid_boxes": valid, "status": status,
        "invalid_box_indices": invalid_indices, "out_of_bounds_box_indices": out_of_bounds,
        "image_boundary_touch_box_indices": boundary_touch,
        "full_table_visibility": "not_declared_in_annotation_schema",
    }, [sorted(t.keys()) for t in tables]


def execute(run, summary):
    start = time.perf_counter()
    whitelist = load(WHITELIST)
    ids = whitelist["video_ids"]
    require(whitelist.get("role") == "development" and whitelist.get("count") == 121,
            "Require explicit development-121 whitelist")
    require(len(ids) == 121 and len(set(ids)) == 121, "Wrong or duplicate whitelist IDs")
    require(all(re.fullmatch(r"\d{2}_\d{3}", v) for v in ids), "Unexpected video ID format")
    allowed = set(ids)
    native = load(RUNTIME / "videos.json")["clips"]
    require({v["clip_id"] for v in native} == allowed and len(native) == len(ids),
            "Native video index must contain exactly whitelist IDs")
    native = {v["clip_id"]: v for v in native}
    for vid in ids:
        v = native[vid]
        pts = v["pts_seconds"]
        require(len(pts) == v["frame_count"] and len(pts) > 1, f"Bad PTS length: {vid}")
        require(all(math.isfinite(p) for p in pts) and all(b > a for a, b in zip(pts, pts[1:])),
                f"PTS must be finite and strictly increasing: {vid}")

    # Inspect only timing/dimension fields; never consult detection or event fields.
    observed = defaultdict(dict)
    observations_count = 0
    padding_count = 0
    with (RUNTIME / "observations.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            vid = row["video_id"]
            require(vid in allowed, "Observation outside whitelist")
            v = native[vid]
            require((row["width"], row["height"]) == (v["width"], v["height"]),
                    f"Observation dimension mismatch: {vid}")
            observations_count += 1
            frame = row["native_frame"]
            if frame is None:
                require(row["native_pts_seconds"] is None and row["center_is_padding"],
                        f"Unexpected null native frame: {vid}")
                padding_count += 1
                continue
            require(isinstance(frame, int) and 0 <= frame < v["frame_count"], "Bad native frame")
            require(frame not in observed[vid], f"Duplicate observation native frame: {vid}/{frame}")
            require(abs(row["native_pts_seconds"] - v["pts_seconds"][frame]) <= 1e-9,
                    f"Observation PTS mismatch: {vid}/{frame}")
            observed[vid][frame] = row["native_pts_seconds"]

    archive_record = load(ARCHIVE_RECORD)
    archive_matches = [r for r in archive_record["archives"] if r["name"] == ARCHIVE.name]
    require(len(archive_matches) == 1, "Archive identity record ambiguous")
    archive_identity = archive_matches[0]
    require(ARCHIVE.stat().st_size == archive_identity["bytes"], "Archive size changed")
    source_identity = {
        "path": relative(ARCHIVE), "bytes": ARCHIVE.stat().st_size,
        "sha256": archive_identity["sha256"],
        "sha256_status": "reused_existing_verification_not_rehashed_this_run",
        "verification_record": file_ref(ARCHIVE_RECORD),
        "verification_record_ended_at": archive_record.get("ended_at"),
    }
    totals = Counter()
    table_schema_keys = Counter()
    videos = []
    metadata = []
    member_manifest = []
    with zipfile.ZipFile(ARCHIVE) as z:
        for vid in ids:
            # Construct member from authorized ID before reading any annotation payload.
            member = "pp_train_data/annotations/" + vid.replace("_", "/") + ".json"
            raw = z.read(member)
            annotation = json.loads(raw)
            require(annotation["video_id"] == vid, f"Annotation ID mismatch: {vid}")
            v = native[vid]
            width, height, n = v["width"], v["height"], v["frame_count"]
            require((annotation["frame_width"], annotation["frame_height"], annotation["num_frames"])
                    == (width, height, n), f"Annotation/media metadata mismatch: {vid}")
            require([f["frame_id"] for f in annotation["frames"]] == list(range(n)),
                    f"Annotation frame IDs not complete native zero-based sequence: {vid}")
            expected_video_path = "rallies_videos/" + vid.replace("_", "/") + ".mp4"
            require(annotation["video_path"] == expected_video_path, f"Video path mismatch: {vid}")
            video_member = "pp_train_data/" + expected_video_path
            video_info = z.getinfo(video_member)  # ZIP directory metadata only; no media bytes read.
            member_manifest.append({
                "video_id": vid, "annotation_member": member,
                "annotation_sha256": hashlib.sha256(raw).hexdigest(), "annotation_bytes": len(raw),
                "video_member": video_member, "video_member_bytes": video_info.file_size,
                "video_member_crc32": f"{video_info.CRC:08x}",
                "native_media_sha256": v["media_sha256"],
                "media_match_scope": "member_path_dimensions_frame_count_and_zero_based_schema; no_video_rehash_or_decode",
            })
            pts = v["pts_seconds"]
            duration = pts[-1] - pts[0] + statistics.median(b - a for a, b in zip(pts, pts[1:]) if b > a)
            frames = []
            for frame in annotation["frames"]:
                item, keys = table_frame(frame, pts[frame["frame_id"]], width, height)
                frames.append(item)
                for key_list in keys:
                    table_schema_keys.update(key_list)
                totals["frames"] += 1
                totals["frames_" + item["status"]] += 1
                totals["frames_with_image_boundary_touch"] += bool(item["image_boundary_touch_box_indices"])
            samples = []
            for target in TARGETS:
                frame_id = closest_frame(pts, pts[0] + target)
                samples.append({"target_relative_seconds": target,
                                "relative_seconds": pts[frame_id] - pts[0],
                                "target_error_seconds": pts[frame_id] - (pts[0] + target),
                                "observation_native_frame_present": frame_id in observed[vid],
                                **frames[frame_id]})
                totals["samples_" + frames[frame_id]["status"]] += 1
            missing_observations = sorted(set(range(n)) - set(observed[vid]))
            all_valid = [box for f in frames for box in f["valid_boxes"]]
            single = [f for f in frames if f["status"] == "single_valid"]
            box_sets = {json.dumps(f["boxes"], sort_keys=True) for f in frames}
            counts = Counter(f["status"] for f in frames)
            totals["videos"] += 1
            totals["videos_with_missing_frames"] += bool(counts["missing"])
            totals["videos_with_multiple_frames"] += bool(counts["multiple"])
            totals["videos_without_valid_box"] += not bool(all_valid)
            totals["videos_with_time_varying_boxes"] += len(box_sets) > 1
            totals["native_frames_without_observation"] += len(missing_observations)
            metadata.append({
                "video_id": vid, "width": width, "height": height, "frame_count": n,
                "duration_seconds": duration, "frame_status_counts": dict(counts),
                "missing_frame_intervals": consecutive_intervals([f["frame_id"] for f in frames if f["status"] == "missing"]),
                "native_frames_without_observation": missing_observations,
                "annotation_metadata_and_frame_ids_match_native_index": True,
                "coordinate_system": "original_frame_pixel_xyxy_no_scaling_zero_based_native_frame_id",
                "distinct_exact_box_sets": len(box_sets),
                "all_valid_box_coordinate_ranges": [[min(b[k] for b in all_valid), max(b[k] for b in all_valid)] for k in range(4)] if all_valid else None,
                "single_box_width_range": [min(f["boxes"][0][2] - f["boxes"][0][0] for f in single), max(f["boxes"][0][2] - f["boxes"][0][0] for f in single)] if single else None,
                "single_box_height_range": [min(f["boxes"][0][3] - f["boxes"][0][1] for f in single), max(f["boxes"][0][3] - f["boxes"][0][1] for f in single)] if single else None,
                "full_table_visibility": "unknown_no_full_table_or_occlusion_metadata",
                "box_semantics_limit": "axis_aligned_table_annotation_not_table_surface_or_corners; frame_boundary_touch_only_a_risk_flag",
            })
            videos.append({"video_id": vid, "width": width, "height": height, "frame_count": n,
                           "duration_seconds": duration, "pts_seconds": pts,
                           "samples": samples, "frame_boxes": frames})
    totals["samples"] = len(ids) * len(TARGETS)
    totals["observation_rows"] = observations_count
    totals["observation_padding_rows"] = padding_count
    require(totals["videos"] == 121 and totals["frames"] == sum(v["frame_count"] for v in native.values()),
            "Output coverage differs from whitelist/native index")
    scope = {"table_gt_oracle_condition_only": True, "ball_or_event_gt_used": False,
             "model_training_runs": 0, "model_inference_runs": 0, "event_scoring_calls": 0,
             "video_frames_decoded": 0, "protected_or_public_annotation_members_read": 0}
    manifest = {
        "schema": "table_gt_oracle_inputs.v1", "whitelist": file_ref(WHITELIST),
        "native_videos": file_ref(RUNTIME / "videos.json"),
        "native_observations": file_ref(RUNTIME / "observations.jsonl"),
        "extractor": file_ref(Path(__file__)), "old_table_training_schema_reference": file_ref(OLD_TABLE_CODE),
        "archive": source_identity, "members_read": member_manifest,
        "sampling": {"relative_seconds": list(TARGETS), "origin": "first_native_pts",
                     "nearest_tie_break": "earlier_native_frame_with_1e-12_seconds_numerical_tie_tolerance",
                     "skip_missing_or_multiple": False,
                     "duration": "last_pts-first_pts+median_positive_native_pts_interval"},
        "table_annotation_field_counts": dict(table_schema_keys), "scope": scope,
    }
    save(run / "input_manifest.json", manifest)
    save(run / "table_evidence.json", {"schema": "table_gt_oracle_evidence.v1",
                                       "input_manifest": "input_manifest.json", "videos": videos}, pretty=False)
    save(run / "video_metadata.json", {"schema": "table_gt_oracle_metadata.v1", "videos": metadata})
    outputs = {key: file_ref(run / filename) for key, filename in (
        ("table_evidence", "table_evidence.json"), ("video_metadata", "video_metadata.json"),
        ("input_manifest", "input_manifest.json"))}
    result = {"schema": "table_gt_oracle_summary.v1", "completed_at": datetime.now(timezone.utc).isoformat(),
              "location": "local Windows D:/mCloudDownload", "elapsed_seconds": time.perf_counter() - start,
              "counts": dict(totals), "whitelist": file_ref(WHITELIST),
              "outputs": outputs, "scope": scope,
              "limitations": ["GT rectangles are an oracle condition, not predicted-table evidence.",
                              "Complete-table visibility is not declared; no visual completeness audit performed.",
                              "Native videos.json is the full PTS source; observation-stream absent native frames are retained and flagged.",
                              "Archive SHA is cited from prior verification with current size check, not rehashed.",
                              "Original media bytes were not rehashed or decoded; matching relies on annotation/native metadata and zero-based schema."]}
    save(summary, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    summary = args.summary.resolve()
    require(run.is_relative_to(EXP / "runs"), "Run output must stay in this experiment/runs")
    require(summary.is_relative_to(EXP / "analysis"), "Summary must stay in this experiment/analysis")
    require(not run.exists() and not summary.exists(), "Refuse to overwrite an existing run/summary")
    run.mkdir(parents=True)
    status = {"schema": "table_gt_oracle_run_status.v1", "started_at": datetime.now(timezone.utc).isoformat(),
              "task_id": "table_boxes_extract", "command": [sys.executable, *sys.argv],
              "cwd": str(Path.cwd()), "exit_code": None, "status": "running"}
    save(run / "run_status.json", status)
    try:
        result = execute(run, summary)
        status.update(status="completed", exit_code=0, completed_at=datetime.now(timezone.utc).isoformat(),
                      summary=file_ref(summary), outputs=result["outputs"])
        print(json.dumps({"status": "completed", "counts": result["counts"], "summary": relative(summary)}, ensure_ascii=False))
    except Exception:
        status.update(status="failed", exit_code=1, completed_at=datetime.now(timezone.utc).isoformat(),
                      traceback=traceback.format_exc())
        raise
    finally:
        save(run / "run_status.json", status)


if __name__ == "__main__":
    main()
