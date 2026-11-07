"""Prepare user-authorized fixed-candidate confirmation33 evaluation inputs.

Original media bytes and decoded PTS are preserved. The established annotation
converter is reused unchanged; no candidate predictions are opened or scored.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout, redirect_stderr
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback
import zipfile

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
FOUND = ROOT / "experiments/20261102_research_foundation"
REUSE = ROOT / "experiments/20261103_annotation_reuse/code/reuse_prepare.py"
INVENTORY = FOUND / "code/data_inventory.py"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
EXPECTED = {
    "labels": "dd831b355926b1eee8521e8efafda60a02d4072288ce9b561898ac21f0646b76",
    "archive": "c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17",
    "split": "917dac17a08c0fac41ed4ed9c2f6159be34fb1bcd7cebb54bd9d4c955a396957",
    "scope": "891cfe5d8ae10316e0709be46a343b7c0fe4fac7e16984c7dacb06271388c117",
    "inventory_helper": "fe6be47e6327294d60703aeb624e0c1db6619477294fc5905158d99a8f540bc7",
    "annotation_helper": "20b0bcd7e3a58d8f266b2e74a22cc662acffa43591e7e3f359308d53e4f8d053",
    "scorer": "051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3",
}
ARMS = ["OFFICIAL", "STATIC_FINAL", "DENSE_UNION", "WINDOW", "EARLY_UNION", "STREAM3D_TABLE_FAST", "MASKED_GAP"]
LIMITS = [
    "Fixed-version evaluation and selection only; no training, normalization fitting or tuning on these 33 videos.",
    "Coverage relies on original full-video completion declarations, not independent expert certification of no missed events.",
    "Strict means the original closed time interval without additional tolerance; 40ms is a fixed diagnostic only.",
    "Original uncertainty and entire overlapping contact intervals are excluded by the unchanged annotation reuse closure rules.",
    "Prior exposure and selection among seven candidates prevent a new blind-test claim.",
    "Temporal labels do not provide independently verified exact touch-table XY; no coordinate or official-score claim.",
]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def prepare(run, av_root):
    if av_root:
        sys.path.append(str(av_root))
    import av
    paths = {
        "use_policy": HERE / "data/use_policy_v001.json",
        "candidates": HERE / "candidates_v001.json",
        "scope": FOUND / "data/protected_videos.json",
        "split": ROOT / "experiments/20261016_event_verifier/analysis/split.json",
        "labels": ROOT / "04_训练集事件标注_154段.json",
        "archive": ROOT / "官方乒乓球数据_20261011/01_官方原版训练集_154段.zip",
        "prepared_native_axis": ROOT / "experiments/20261016_event_verifier/prepared/dataset.json",
        "annotation_helper": REUSE, "inventory_helper": INVENTORY, "scorer": SCORER,
        "prepare_code": Path(__file__),
    }
    hashes = {key: sha(path) for key, path in paths.items()}
    for key, expected in EXPECTED.items():
        if hashes[key] != expected:
            raise ValueError("Immutable source identity changed: " + key)
    if hashes["prepared_native_axis"] != load(FOUND / "analysis/data_inventory_v002.json")["prepared_sha256"]:
        raise ValueError("Original native-axis reference changed")
    policy, candidates, scope, split = [load(paths[k]) for k in ("use_policy", "candidates", "scope", "split")]
    if policy["frozen_candidate_names"] != ARMS or [arm["name"] for arm in candidates["arms"]] != ARMS:
        raise ValueError("Seven candidate identities must be frozen before data preparation")
    if policy["scope_source_sha256"] != hashes["scope"] or candidates["scope_source_sha256"] != hashes["scope"]:
        raise ValueError("Authorized scope identity differs")
    allowed, excluded = set(scope["video_ids"]), set(split["train"] + split["development"])
    if len(allowed) != 33 or allowed != set(split["confirmation"]) or allowed & excluded:
        raise ValueError("Authorized confirmation33 membership differs")
    sources = {key: {"path": str(path.relative_to(ROOT)).replace("\\", "/"), "sha256": hashes[key]}
               for key, path in paths.items()}
    protocol = {
        "schema": "confirmation33_data_preparation.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate_freeze_utc": candidates["frozen_at_utc"], "source_inputs": sources,
        "video_ids": sorted(allowed), "training_authorized": False, "prediction_outputs_read": False,
        "annotation_method": "Unchanged reuse_prepare.build_clip and completion_claim, original native PTS, full unknown-interval closure",
        "metric_tolerances_seconds": {"strict": 0.0, "diagnostic40ms": 0.04},
        "coordinate_evaluation": False, "limits": LIMITS,
    }
    save(run / "preparation_protocol.json", protocol)
    inv, reuse = module(INVENTORY, "fixed33_inventory"), module(REUSE, "fixed33_annotation_reuse")
    # The user-authorized allowlist is 33 for this fixed evaluation only. Other
    # source records are excluded before JSON decoding; old policy is unchanged.
    labels = inv.allowed_records(paths["labels"], allowed, excluded, allowed | excluded)
    old_axes = inv.allowed_records(paths["prepared_native_axis"], allowed, excluded, allowed | excluded)
    families = {vid: family for family, info in scope["families"].items() for vid in info["video_ids"]}
    input_dir = run / "input/native33"
    (input_dir / "videos").mkdir(parents=True)
    clips, manifests, audits, timeline_clips, dispositions = [], [], [], [], []
    with zipfile.ZipFile(paths["archive"]) as archive:
        for number, vid in enumerate(sorted(allowed), 1):
            label, old = labels[vid], old_axes[vid]
            raw = archive.read(label["video_path"])
            digest = hashlib.sha256(raw).hexdigest()
            if digest != label["source_sha256"] or digest != old["video_sha256"]:
                raise ValueError("Original media identity mismatch: " + vid)
            video = input_dir / "videos" / (vid + ".mp4")
            with video.open("xb") as stream:
                stream.write(raw)
            if sha(video) != digest:
                raise ValueError("Restored media bytes differ: " + vid)
            pts = []
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                stream.thread_count = 2
                rate, width, height = stream.average_rate, stream.width, stream.height
                container_seconds = container.duration / av.time_base if container.duration is not None else None
                for frame in container.decode(stream):
                    if frame.pts is None or frame.time_base is None:
                        raise ValueError("Missing decoded PTS: " + vid)
                    t = float(frame.pts * frame.time_base)
                    if not math.isfinite(t) or (pts and t <= pts[-1]):
                        raise ValueError("Non-monotonic decoded PTS: " + vid)
                    pts.append(t)
            if len(pts) != label["num_frames"] or len(pts) != len(old["native_times"]):
                raise ValueError("Native frame count differs: " + vid)
            if (width, height) != (label["frame_width"], label["frame_height"]):
                raise ValueError("Native dimensions differ: " + vid)
            error = max(abs(a - b) for a, b in zip(pts, old["native_times"]))
            if error > 1e-8:
                raise ValueError("Native PTS differ from original reference: " + vid)
            deltas = [b - a for a, b in zip(pts, pts[1:])]
            median = statistics.median(deltas)
            gaps = [dict(before_frame_id=i, after_frame_id=i + 1, before_pts_seconds=pts[i],
                         after_pts_seconds=pts[i + 1], delta_seconds=dt, at_final_transition=i == len(pts) - 2)
                    for i, dt in enumerate(deltas) if dt > 1.5 * median + 1e-8]
            relative = "videos/" + vid + ".mp4"
            manifests.append(dict(video_id=vid, path=relative, angle="unknown", fps=max(1, int(round(float(rate)))),
                                  width=width, height=height, n_frames=len(pts)))
            clip = dict(video_id=vid, clip_id=vid, source_video_id=vid, input_video_id=vid,
                        original_role="confirmation", source_group=vid.split("_")[0], camera_family=families[vid],
                        path=relative, width=width, height=height, frame_count=len(pts), pts_seconds=pts,
                        media_sha256=digest, bytes=len(raw), native_average_rate=str(rate),
                        pts_span_seconds=pts[-1] - pts[0], container_duration_seconds=container_seconds,
                        source_pts_gaps=gaps)
            converted, disposition = reuse.build_clip(label, clip)
            converted.update(source_video_id=vid, input_video_id=vid, source_group=clip["source_group"])
            clips.append(clip)
            timeline_clips.append(converted)
            dispositions.append(disposition)
            audits.append(dict(video_id=vid, source_zip_member=label["video_path"], media_sha256=digest,
                               original_bytes=len(raw), actual_pts_vs_legacy_max_abs_error=error,
                               minimum_delta_seconds=min(deltas), median_delta_seconds=median,
                               maximum_delta_seconds=max(deltas), source_pts_gaps=gaps))
            print(f"Verified {number}/33 {vid}: {len(pts)} original frames", flush=True)
    save(input_dir / "manifest.json", {"videos": manifests})
    save(input_dir / "native_index.json", {"schema": "native33-original-input.v1", "clips": clips})
    data = {
        "schema": "confirmation33_data.v1", "input_directory": "input/native33",
        "expected_video_count": len(clips), "expected_frame_count": sum(c["frame_count"] for c in clips),
        "video_ids": sorted(allowed), "manifest_sha256": sha(input_dir / "manifest.json"),
        "native_index_sha256": sha(input_dir / "native_index.json"), "clips": clips,
        "original_media_bytes": sum(c["bytes"] for c in clips),
        "pts_span_seconds": sum(c["pts_span_seconds"] for c in clips),
        "container_duration_seconds": sum(c["container_duration_seconds"] for c in clips if c["container_duration_seconds"] is not None),
        "source_archive_sha256": hashes["archive"], "scope_sha256": hashes["scope"],
        "candidates_sha256": hashes["candidates"], "resampling": False, "transcoding": False,
        "manifest_fps_policy": "Nearest integer container average for official metadata only; decoded PTS and original media are unchanged.",
        "pts_gap_policy": "Diagnostic delta > 1.5 * per-video median + 1e-8, same as native121; no frame removal or input splitting.",
    }
    save(run / "data_manifest.json", data)
    timeline = {
        "schema": "temporal_confirmation_timeline.v1", "scope": "Authorized fixed seven-version confirmation33 evaluation",
        "coverage_authority": "original_agent_visual_full_video_completion_claim", "labels_reannotated": False,
        "prediction_outputs_seen_during_prepare": False, "source_label_sha256": hashes["labels"],
        "protocol_sha256": sha(run / "preparation_protocol.json"), "limitations": LIMITS, "clips": timeline_clips,
    }
    scorer = module(SCORER, "fixed33_frozen_scorer")
    validated = scorer.validate_timeline(timeline)
    coverage = scorer.coverage(validated)
    save(run / "evaluation/timeline.json", timeline)
    save(run / "evaluation/coverage.json", coverage)
    save(run / "evaluation/source_disposition.json", {"clips": dispositions})
    save(run / "evaluation/groundtruth_temporal.json", {
        "schema": "temporal_interval_groundtruth.v1", "exact_xy_available": False,
        "authoritative_timeline": "timeline.json", "clips": [{"clip_id": c["clip_id"], "events": c["events"]} for c in timeline_clips],
    })
    save(run / "media_audit.json", {"clips": audits})
    summary = {
        "status": "passed", "videos": len(clips), "frames": data["expected_frame_count"], "bytes": data["original_media_bytes"],
        "pts_span_seconds": data["pts_span_seconds"], "container_duration_seconds": data["container_duration_seconds"],
        "source_groups": dict(Counter(c["source_group"] for c in clips)), "camera_families": dict(Counter(c["camera_family"] for c in clips)),
        "actual_average_fps_range": [min(float(__import__('fractions').Fraction(c["native_average_rate"])) for c in clips),
                                     max(float(__import__('fractions').Fraction(c["native_average_rate"])) for c in clips)],
        "completion_claim_counts": dict(Counter(d["completion_claim"]["mapping"] for d in dispositions)),
        "accepted_by_kind": dict(Counter(e["kind"] for c in timeline_clips for e in c["events"])),
        "unresolved_proposals": sum(len(c["partial_positive_diagnostics"]) for c in timeline_clips),
        "whole_video_unknown": [d["video_id"] for d in dispositions if d["unknown_frames"] == d["frame_count"]],
        "coverage": coverage["total"], "actual_pts_vs_legacy_max_abs_error": max(a["actual_pts_vs_legacy_max_abs_error"] for a in audits),
        "diagnostic_pts_gaps": sum(len(c["source_pts_gaps"]) for c in clips),
        "source_bytes_preserved": True, "all_original_frames_preserved": True, "input_directory": str(input_dir.relative_to(ROOT)).replace("\\", "/"),
        "data_manifest_path": str((run / "data_manifest.json").relative_to(ROOT)).replace("\\", "/"),
        "timeline_path": str((run / "evaluation/timeline.json").relative_to(ROOT)).replace("\\", "/"),
        "groundtruth_path": str((run / "evaluation/groundtruth_temporal.json").relative_to(ROOT)).replace("\\", "/"),
        "timeline_sha256": sha(run / "evaluation/timeline.json"), "scorer_sha256": hashes["scorer"],
        "annotation_helper_sha256": hashes["annotation_helper"], "scorer_path": sources["scorer"]["path"],
        "data_manifest_sha256": sha(run / "data_manifest.json"), "manifest_sha256": data["manifest_sha256"],
        "prepare_code_sha256": hashes["prepare_code"], "protocol_sha256": sha(run / "preparation_protocol.json"),
        "candidate_freeze_sha256": hashes["candidates"], "use_policy_sha256": hashes["use_policy"],
        "metric_tolerances_seconds": protocol["metric_tolerances_seconds"], "exact_xy_evaluation": False,
        "evaluation_calls": 0, "historical_prediction_files_read": 0, "training_runs": 0, "model_inference_runs": 0, "ssh_connections": 0,
        "python": sys.version, "pyav_version": av.__version__, "limits": LIMITS,
    }
    artifacts = {str(p.relative_to(run)).replace("\\", "/"): sha(p) for p in run.rglob("*.json")}
    save(run / "seal.json", {"source_inputs": sources, "artifact_sha256": artifacts, "summary": summary,
                             "completed_utc": datetime.now(timezone.utc).isoformat()})
    save(HERE / "analysis/data_preparation_v001.json", summary)
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, default=HERE / "runs/data_v001")
    parser.add_argument("--av-root", type=Path)
    args = parser.parse_args()
    run = args.run.resolve()
    if not run.is_relative_to((HERE / "runs").resolve()) or run.exists():
        raise ValueError("Use a new preparation run within this experiment")
    run.mkdir(parents=True)
    start, stamp, exit_code = time.perf_counter(), datetime.now(timezone.utc).isoformat(), 1
    with (run / "console.log").open("x", encoding="utf-8") as log, redirect_stdout(log), redirect_stderr(log):
        try:
            prepare(run, args.av_root)
            exit_code = 0
        except Exception:
            traceback.print_exc()
    save(run / "run_status.json", {"started_utc": stamp, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "seconds": time.perf_counter() - start, "exit_code": exit_code, "command": sys.argv,
        "console_sha256": sha(run / "console.log"), "prepare_code_sha256": sha(__file__), "predictions_read": False,
        "training_runs": 0, "model_inference_runs": 0, "ssh_connections": 0})
    print(f"Data preparation exit={exit_code}; log={run / 'console.log'}", flush=True)
    sys.exit(exit_code)
