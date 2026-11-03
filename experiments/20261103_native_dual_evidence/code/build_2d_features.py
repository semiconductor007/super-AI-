"""Build all 921 label-free 2D feature rows from the sealed native121 reservoir.

No labels are parsed or copied. Group/ID/availability metadata is separate from
numeric arrays. This is not a training-ready dataset or a model evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE = EXP / "versions/evidence_v001/participant/pingpang/participant/native_dual_features_v001"
CONTRACT = EXP / "data/feature_contract_v001.json"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
RESERVOIR_MANIFEST_SHA = "18c7105452349dda0cf2400f75b98e8bc625b73055fbdb9874a31c4be15494a2"
CONTRACT_SHA = "d04c4a0feac03f77252d069990ee3bb34011f140b61949d82c9ebab262ff71ee"
FEATURE_SHA = "8868301ca0f88f84699007bab2120eeb0dad10e7af74f07d797365ce3eab3159"
CHECKS_SHA = "52e94d860172415c91469a7470a0abb35f511857f46621d19f68d87acb019b5a"
PAYLOADS = ("runtime/videos.json", "runtime/observations.jsonl", "runtime/candidates.jsonl",
            "metadata/video_groups.json", "summary.json", "source/verified_inputs.json")


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def safe_path(base, relative):
    parts = PurePosixPath(relative)
    require(not parts.is_absolute() and ".." not in parts.parts and "\\" not in relative and ":" not in relative,
            "Unsafe source path")
    p = base.joinpath(*parts.parts).resolve()
    require(p.is_relative_to(base.resolve()), "Source path escapes permitted root")
    return p


def execute(args):
    import numpy as np
    sys.path.insert(0, str(PACKAGE.parent))
    from native_dual_features_v001.features import extract_candidate, SLOT_CHANNELS, SUMMARY_NAMES, MASK_CHANNELS

    require(sha(CONTRACT) == CONTRACT_SHA and sha(PACKAGE / "features.py") == FEATURE_SHA, "Frozen feature method changed")
    require(sha(args.checks) == CHECKS_SHA, "Feature-check receipt changed")
    check = load(args.checks)
    require(check["passed"] is True and check["checks_passed"] == 30, "Feature checks not passed")
    require(check["source_sha256"]["data/feature_contract_v001.json"] == CONTRACT_SHA
            and check["source_sha256"]["versions/evidence_v001/participant/pingpang/participant/native_dual_features_v001/features.py"] == FEATURE_SHA,
            "Feature checks refer to different method")
    require(sha(args.reservoir / "manifest.json") == RESERVOIR_MANIFEST_SHA, "Sealed reservoir manifest changed")
    manifest = load(args.reservoir / "manifest.json")
    records = {r["path"]: r for r in manifest["files"]}
    input_paths = {"reservoir_manifest": args.reservoir / "manifest.json", "contract": CONTRACT,
                   "features": PACKAGE / "features.py", "package_init": PACKAGE / "__init__.py",
                   "build_script": Path(__file__), "feature_checks": args.checks}
    for relative in PAYLOADS:
        path = safe_path(args.reservoir, relative)
        require(relative in records and sha(path) == records[relative]["sha256"]
                and path.stat().st_size == records[relative]["bytes"], f"Reservoir payload changed: {relative}")
        input_paths[relative] = path
    sources = {r["name"]: r for r in load(input_paths["source/verified_inputs.json"])}
    for key in ("development_ids", "protected_ids"):
        path = safe_path(ROOT, sources[key]["path"])
        require(sha(path) == sources[key]["sha256"], "Allowed/protected ID source changed")
        input_paths[key] = path
    before = {k: sha(p) for k, p in input_paths.items()}
    allowed = set(load(input_paths["development_ids"])["video_ids"])
    protected = set(load(input_paths["protected_ids"])["video_ids"])
    require(len(allowed) == 121 and len(protected) == 33 and not allowed & protected, "121/33 ID gate failed")
    videos = load(input_paths["runtime/videos.json"])["clips"]
    vi = {v["clip_id"]: v for v in videos}
    groups = load(input_paths["metadata/video_groups.json"])
    require(len(vi) == len(videos) == 121 and set(vi) == set(groups) == allowed
            and len(set(groups.values())) == 10, "Native121/family identities differ")
    for vid, v in vi.items():
        pts = v["pts_seconds"]
        require(type(v["frame_count"]) is int and len(pts) == v["frame_count"]
                and all(type(t) in (int, float) and math.isfinite(t) for t in pts)
                and all(b > a for a, b in zip(pts, pts[1:])), f"Source clock invalid: {vid}")
        require(type(v["width"]) is int and type(v["height"]) is int
                and v["width"] > 0 and v["height"] > 0, "Invalid source dimensions")
    require(sum(v["frame_count"] for v in videos) == 19778, "Native frame total differs")
    observations = lines(input_paths["runtime/observations.jsonl"])
    by_input, feature_obs, next_input = {}, defaultdict(list), Counter()
    padding_count = 0
    for o in observations:
        vid, f = o["video_id"], o["input_frame"]
        require(vid in allowed and vid not in protected, "Observation outside allowed121")
        v = vi[vid]
        require(type(f) is int and f == next_input[vid] and f < v["frame_count"], "Raw input sequence changed")
        next_input[vid] += 1
        require((o["width"], o["height"]) == (v["width"], v["height"])
                and o["input_pts_seconds"] == v["pts_seconds"][f], "Raw input size/PTS identity changed")
        by_input[vid, f] = o
        if f == 0:
            require(o["center_is_padding"] is True and o["native_frame"] is None
                    and o["native_pts_seconds"] is None, "Padding masquerades as a native observation")
            padding_count += 1
            continue
        require(o["center_is_padding"] is False and o["native_frame"] + 1 == f
                and o["native_pts_seconds"] == v["pts_seconds"][o["native_frame"]], "ch1 identity changed")
        d = o["detection"]
        if d is None:
            continue
        require(set(d) == {"x", "y", "conf"} and all(type(d[k]) in (int, float) and math.isfinite(d[k]) for k in d)
                and 0 <= d["x"] < v["width"] and 0 <= d["y"] < v["height"] and 0 <= d["conf"] <= 1,
                "Invalid source detection; real build must stop")
        feature_obs[vid].append({"frame_id": o["native_frame"], "pts": o["native_pts_seconds"], **d})
    require(len(observations) == 19778 and padding_count == 121 and
            all(next_input[v] == vi[v]["frame_count"] for v in allowed), "Incomplete raw observation sequence")
    candidates = lines(input_paths["runtime/candidates.jsonl"])
    require(len(candidates) == 921 and len({c["candidate_id"] for c in candidates}) == 921, "Candidate count/unique IDs changed")
    sequences, summaries, masks = [], [], {k: [] for k in MASK_CHANNELS}
    slot_frames, slot_times, center_frames, center_times, motion = [], [], [], [], []
    metadata, slot_rows, counts = [], [], defaultdict(Counter)
    for row_index, c in enumerate(candidates):
        vid, center = c["video_id"], c["native_frame"]
        require(vid in allowed and vid not in protected and type(center) is int
                and c["candidate_id"] == f"{vid}:{center}", "Candidate identity is invalid")
        v, detection = vi[vid], c["center_observation"]
        require(0 <= center < v["frame_count"] and detection["input_frame"] == center + 1,
                "Candidate center must already be native")
        o = by_input[vid, detection["input_frame"]]
        require(o["native_frame"] == center and o["detection"] == {k: detection[k] for k in ("x", "y", "conf")}
                and o["native_pts_seconds"] == c["native_pts_seconds"] == v["pts_seconds"][center]
                and (c["width"], c["height"]) == (v["width"], v["height"]), "Exact candidate center differs from source")
        result = extract_candidate(feature_obs[vid], center, v["pts_seconds"], v["width"], v["height"])
        require(result["status_2d"] == "available" and result["reason"] == "ok"
                and result["slots"][7]["native_frame"] == center, "Unexpected unavailable2D for one of the sealed 921 exact centers")
        require(result["geometry_evidence"]["status"] == "not_attempted", "Build must not invent geometry attempts")
        sequences.append(result["sequence_2d"]); summaries.append(result["summary_2d"])
        for key in masks:
            masks[key].append(result["masks"][key])
        slot_frames.append([s["native_frame"] if s["observed"] else -1 for s in result["slots"]])
        slot_times.append([s["pts_seconds"] if s["observed"] else 0. for s in result["slots"]])
        center_frames.append(center); center_times.append(c["native_pts_seconds"])
        motion.append(result["center_motion_reliable"])
        metadata.append({"row_index": row_index, "candidate_id": c["candidate_id"], "video_id": vid,
                         "camera_family": groups[vid], "status_2d": result["status_2d"],
                         "geometry_evidence": result["geometry_evidence"], "feature_use": "none; identity/group metadata only"})
        slot_rows.append({"row_index": row_index, "candidate_id": c["candidate_id"], "slots": result["slots"],
                          "diagnostics": result["diagnostics"]})
        for group in ("overall", groups[vid]):
            counts[group].update(candidates=1, available_2d=1, geometry_not_attempted=1,
                center_motion_reliable=int(result["center_motion_reliable"]),
                observed_slots=sum(result["masks"]["observed"]), confident_slots=sum(result["masks"]["confident"]))
    arrays = {"sequence_2d": np.asarray(sequences, dtype=np.float64),
              "summary_2d": np.asarray(summaries, dtype=np.float64),
              "slot_native_frames": np.asarray(slot_frames, dtype=np.int64),
              "slot_pts_seconds": np.asarray(slot_times, dtype=np.float64),
              "center_native_frame": np.asarray(center_frames, dtype=np.int64),
              "center_pts_seconds": np.asarray(center_times, dtype=np.float64),
              "available_2d": np.ones(921, dtype=bool), "center_motion_reliable": np.asarray(motion, dtype=bool),
              "slot_channel_names": np.asarray(SLOT_CHANNELS), "summary_names": np.asarray(SUMMARY_NAMES)}
    arrays.update({"mask_" + k: np.asarray(v, dtype=bool) for k, v in masks.items()})
    require(arrays["sequence_2d"].shape == (921, 15, 23) and arrays["summary_2d"].shape == (921, 27)
            and np.isfinite(arrays["sequence_2d"]).all() and np.isfinite(arrays["summary_2d"]).all(), "Feature shape/numeric failure")
    np.savez_compressed(args.output / "features_2d.npz", **arrays)
    with np.load(args.output / "features_2d.npz", allow_pickle=False) as back:
        require(set(back.files) == set(arrays) and all(np.array_equal(back[k], arrays[k]) for k in arrays), "NPZ roundtrip changed arrays")
    save_lines(args.output / "metadata/candidate_index.jsonl", metadata)
    save_lines(args.output / "metadata/slot_records.jsonl", slot_rows)
    for source, name in ((Path(__file__), "build_2d_features.py"), (PACKAGE / "features.py", "features.py"),
                         (PACKAGE / "__init__.py", "__init__.py"), (CONTRACT, "feature_contract_v001.json")):
        target = args.output / "source" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        require(sha(source) == sha(target), "Source copy changed bytes")
    require(before == {k: sha(p) for k, p in input_paths.items()}, "Input/source changed during build")
    save(args.output / "source/input_receipt.json", {"inputs": {k: {"path": str(p), "sha256": before[k]} for k, p in input_paths.items()},
         "labels_parsed": False, "labels_copied": False, "source_family_fit": False})
    summary = {"schema": "native_dual_2d_build_summary.v1", "completed": True,
        "videos": 121, "native_frames": 19778, "candidates": 921, "rows_dropped": 0,
        "sequence_shape": [921, 15, 23], "summary_shape": [921, 27],
        "counts": {k: dict(v) for k, v in sorted(counts.items())},
        "parent_count_reference_only": 799, "center_eligible_reference_only": 758,
        "dataset_training_ready": False, "new_context_or_interval_supervision_constructed": False,
        "geometry_status": "All not_attempted; no 3D successes/failures invented and no geometry-based exclusions",
        "source_groups": "Separate metadata/candidate_index.jsonl only; never numeric feature inputs",
        "missing_slot_metadata": "slot_native_frames=-1 and slot_pts_seconds=0 require mask_observed; zeros do not indicate real missing-frame time",
        "contract_sha256": CONTRACT_SHA, "feature_source_sha256": FEATURE_SHA,
        "reservoir_manifest_sha256": RESERVOIR_MANIFEST_SHA, "feature_checks_sha256": CHECKS_SHA,
        "code_sha256": sha(Path(__file__)), "npz_sha256": sha(args.output / "features_2d.npz"),
        "numpy_version": np.__version__, "model_calls": 0, "training_runs": 0, "scoring_runs": 0,
        "labels_parsed": False, "labels_copied": False, "protected_payloads_read": 0,
        "local_only": ["features_2d.npz", "metadata/candidate_index.jsonl", "metadata/slot_records.jsonl"],
        "limitation": "A feature evidence package only; no model effectiveness or ready-to-train population claim."}
    save(args.output / "summary.json", summary)
    payloads = [{"path": p.relative_to(args.output).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
                for p in sorted(args.output.rglob("*")) if p.is_file() and p.name not in ("manifest.json", "run_status.json", "console.json", "exit_code.txt")]
    save(args.output / "manifest.json", {"schema": "native_dual_2d_build_manifest.v1", "files": payloads,
        "contract_sha256": CONTRACT_SHA, "reservoir_manifest_sha256": RESERVOIR_MANIFEST_SHA,
        "dataset_training_ready": False})
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reservoir", type=Path, default=RESERVOIR)
    p.add_argument("--checks", type=Path, default=EXP / "runs/feature_checks_v001/receipt.json")
    p.add_argument("--output", type=Path, default=EXP / "runs/features_2d_v001")
    a = p.parse_args()
    require(not a.output.exists(), "Refuse to overwrite feature build")
    a.output.mkdir(parents=True)
    start = time.perf_counter()
    status = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "command_argv": [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
        "code_sha256": sha(Path(__file__)), "contract_sha256": sha(CONTRACT),
        "feature_sha256": sha(PACKAGE / "features.py"), "model_calls": 0, "training_runs": 0, "scoring_runs": 0}
    save(a.output / "start_receipt.json", status)
    save(a.output / "run_status.json", status)
    rc = 1
    try:
        summary = execute(a)
        status.update(status="completed", candidates=summary["candidates"], rows_dropped=0,
            dataset_training_ready=False, manifest_sha256=sha(a.output / "manifest.json"), summary_sha256=sha(a.output / "summary.json"))
        rc = 0
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        status.update(exit_code=rc, finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-start)
        save(a.output / "run_status.json", status)
        save(a.output / "console.json", status)
        (a.output / "exit_code.txt").write_text(str(rc)+"\n", encoding="ascii")
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
