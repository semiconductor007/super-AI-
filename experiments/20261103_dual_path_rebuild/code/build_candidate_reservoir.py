"""Prepare allowed121 evidence, preserving all 921 current 2D anchors.

No feature matrix, normalization, model, threshold selection, score or inference.
Center qualification and the full native-interval timeline are distinct training
interfaces. Neither labels nor parent membership enter runtime observation rows.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
import traceback

INPUT_PROTOCOL = "experiments/20261103_candidate_type_refactor/data/dataset_protocol_v001.json"
INPUT_PROTOCOL_SHA = "cca192da87e160b464d98f15307612e98d15bd5cbd009c29aa850c0e9daf79a4"
SOURCE_NAMES = ("development_ids", "protected_ids", "native_index", "raw_ball",
                "first_candidates", "center_qualification", "center_qualification_summary",
                "center_qualification_receipt", "label_timeline", "reuse_label_protocol",
                "p1_predictions", "raw_alignment_reference", "raw_alignment_detector")
CLASSES = {"table_contact": 0, "racket_hit": 1, "background_provisional": 2}
QUALIFICATIONS = {**CLASSES, "reserved_boundary": -1, "excluded_unknown_center": -1,
                  "excluded_table_racket_overlap": -1}
RUNTIME_CANDIDATE_KEYS = {"candidate_id", "video_id", "native_frame", "native_pts_seconds",
                        "width", "height", "center_observation", "availability"}
RUNTIME_OBSERVATION_KEYS = {"video_id", "input_frame", "input_pts_seconds", "native_frame",
                           "native_pts_seconds", "center_is_padding", "width", "height", "detection"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def safe_source(root, relative):
    parts = PurePosixPath(relative)
    require(not parts.is_absolute() and ".." not in parts.parts and "\\" not in relative and ":" not in relative,
            "Unsafe source path")
    result = root.joinpath(*parts.parts).resolve()
    require(result.is_relative_to(root), "Source path escapes workspace")
    return result


def unique_index(rows, key, description):
    result = {}
    for row in rows:
        identity = key(row)
        require(identity not in result, f"Duplicate {description}: {identity}")
        result[identity] = row
    return result


def map_raw(row, meta, expected_input_frame):
    fid = row["input_frame_id"]
    require(type(fid) is int and fid == expected_input_frame and 0 <= fid < meta["frame_count"],
            "Noncontiguous/duplicate raw input frame")
    require((row["width"], row["height"]) == (meta["width"], meta["height"]), "Raw dimensions differ")
    det = row["detection"]
    if det is not None:
        require(set(det) == {"x", "y", "conf"} and all(type(det[k]) in (int, float) and math.isfinite(det[k]) for k in det),
                "Invalid raw detection")
        require(0 <= det["conf"] <= 1, "Invalid confidence")
    # This is the ONLY subtraction: raw ch1 input f observes native source f-1.
    # All downstream candidate/native identities are already native, not shifted.
    native = fid - 1 if fid > 0 else None
    return {"video_id": row["video_id"], "input_frame": fid,
        "input_pts_seconds": meta["pts_seconds"][fid], "native_frame": native,
        "native_pts_seconds": meta["pts_seconds"][native] if native is not None else None,
        "center_is_padding": native is None, "width": meta["width"], "height": meta["height"],
        "detection": det}


def check_center(candidate, observation, meta):
    f = candidate["candidate_native_frame"]
    require(type(f) is int and 0 <= f < meta["frame_count"], "Invalid native candidate frame")
    require(candidate["candidate_input_frame"] == f + 1 and observation["native_frame"] == f,
            "Candidate/raw ch1 identity mismatch; do not subtract native frame twice")
    require(candidate["candidate_native_pts"] == meta["pts_seconds"][f] == observation["native_pts_seconds"],
            "Candidate/native PTS identity mismatch")
    require(observation["detection"] is not None, "Qualified candidate lacks its exact source detection")


def availability(candidate, meta):
    at = candidate.get("at_input_frame")
    phase = candidate.get("phase")
    valid = type(at) is int and 0 <= at < meta["frame_count"]
    if phase == "process_frame" and valid:
        require(at >= candidate["candidate_input_frame"], "Qualification predates center observation")
        return {"phase": phase, "recorded_at_input_frame": at,
            "available_after_native_input_frame": at,
            "available_input_pts_seconds": meta["pts_seconds"][at],
            "basis": "Recorded first qualification after processing this native input frame; media time, not wall-clock latency"}
    return {"phase": phase, "recorded_at_input_frame": at,
        "available_after_native_input_frame": None, "available_input_pts_seconds": None,
        "requires_finish_video": phase == "finish_video",
        "basis": "Finish-only or insufficient record: exact availability media time unknown; last-input value is retained but not substituted"}


def center_target(q):
    require(q["qualification"] in QUALIFICATIONS, "Unrecognized frozen qualification")
    return QUALIFICATIONS[q["qualification"]]


def validate_folds(folds, video_groups):
    videos, families = set(video_groups), set(video_groups.values())
    require(len(folds) == len(families), "One fold per family required")
    held_once = Counter()
    for fold in folds:
        train, held = set(fold["train_video_ids"]), set(fold["held_out_video_ids"])
        require(not train & held and train | held == videos, "Train/held-out video leakage or missing video")
        expected = {v for v, group in video_groups.items() if group == fold["held_out_family"]}
        require(held == expected, "Source family split across train and held-out")
        held_once.update(held)
    require(held_once == Counter({v: 1 for v in videos}), "Each video must be held out exactly once")


def synthetic_checks():
    checks = []
    def rejected(name, fn):
        try:
            fn()
        except ValueError:
            checks.append({"name": name, "passed": True})
            return
        raise AssertionError(f"Failed negative-path check: {name}")
    rejected("duplicate candidate identity", lambda: unique_index([{"f": 4}, {"f": 4}], lambda x: x["f"], "fixture"))
    m = {"frame_count": 3, "width": 10, "height": 10, "pts_seconds": [.039, .081, .13]}
    r = {"video_id": "fixture", "input_frame_id": 2, "width": 10, "height": 10,
         "detection": {"x": 3., "y": 4., "conf": .9}}
    obs = map_raw(r, m, 2)
    c = {"candidate_input_frame": 2, "candidate_native_frame": 1, "candidate_native_pts": .081}
    check_center(c, obs, m)
    require(obs["native_pts_seconds"] == .081, "Native PTS must preserve nonzero/nonuniform times")
    checks.append({"name": "one ch1 mapping with nonzero nonuniform native PTS", "passed": True})
    rejected("already-native candidate shifted twice", lambda: check_center({**c, "candidate_native_frame": 0}, obs, m))
    rejected("duplicate raw input frame", lambda: map_raw(r, m, 1))
    rejected("source family leakage", lambda: validate_folds([
        {"held_out_family": "a", "train_video_ids": ["a2", "b1"], "held_out_video_ids": ["a1"]},
        {"held_out_family": "b", "train_video_ids": ["a1", "a2"], "held_out_video_ids": ["b1"]}],
        {"a1": "a", "a2": "a", "b1": "b"}))
    require(center_target({"qualification": "excluded_unknown_center"}) == -1 and
            center_target({"qualification": "reserved_boundary"}) == -1,
            "Unknown/boundary cannot become background targets")
    checks.append({"name": "unknown and boundary remain excluded targets", "passed": True})
    require(not availability({**c, "phase": "finish_video", "at_input_frame": 2}, m)["available_input_pts_seconds"],
            "Finish availability cannot be invented from last input PTS")
    checks.append({"name": "finish availability remains unknown", "passed": True})
    return {"passed": True, "checks": checks, "real_data_used": False, "model_runs": 0}


def build(root, out, log):
    protocol_path = root / INPUT_PROTOCOL
    require(sha(protocol_path) == INPUT_PROTOCOL_SHA, "Upstream dataset protocol SHA mismatch")
    protocol = load(protocol_path)
    sources, verified = {}, []
    for name in SOURCE_NAMES:
        spec = protocol["sources"][name]
        path = safe_source(root, spec["path"])
        require(sha(path) == spec["sha256"], f"Changed frozen source: {name}")
        sources[name] = path
        verified.append({"name": name, **spec, "bytes": path.stat().st_size})
    # Protected list is ID-only. No payload from any protected video is opened.
    allowed = set(load(sources["development_ids"])["video_ids"])
    protected = set(load(sources["protected_ids"])["video_ids"])
    require(len(allowed) == 121 and len(protected) == 33 and not allowed & protected, "Allowed/protected ID gate")
    native_rows = load(sources["native_index"])["clips"]
    native = unique_index(native_rows, lambda c: c["clip_id"], "native video")
    first = load(sources["first_candidates"])
    timeline = load(sources["label_timeline"])
    timeline_index = unique_index(timeline["clips"], lambda c: c["clip_id"], "timeline video")
    require(set(native) == set(first) == set(timeline_index) == allowed, "Native/candidate/timeline IDs must equal allowed121")
    require(sum(c["frame_count"] for c in native_rows) == 19778, "Native frame total differs")
    video_groups = {}
    for vid, m in native.items():
        pts = m["pts_seconds"]
        require(len(pts) == m["frame_count"] and all(math.isfinite(x) for x in pts) and
                all(b > a for a, b in zip(pts, pts[1:])), "Native PTS invalid")
        t = timeline_index[vid]
        require(t["pts_seconds"] == pts and t["frame_count"] == m["frame_count"] and
                t["media_sha256"] == m["media_sha256"] and t["camera_family"] == m["camera_family"], "Safe timeline/native media identity mismatch")
        video_groups[vid] = m["camera_family"]
    require(len(set(video_groups.values())) == 10, "Expected frozen 10 source families")
    qualifications = load(sources["center_qualification"])
    q_index = unique_index(qualifications, lambda q: (q["clip_id"], q["native_frame"]), "qualification")
    require(len(q_index) == 921 and {q["clip_id"] for q in qualifications} <= allowed, "Qualification ID gate")
    q_receipt = load(sources["center_qualification_receipt"])
    require(q_receipt["output_sha256"]["candidate_qualification.json"] == sha(sources["center_qualification"]), "Qualification receipt chain mismatch")
    parent = load(sources["p1_predictions"])
    p_index = unique_index(parent, lambda p: (p["clip_id"], p["native_frame_id"]), "parent output")
    require(len(parent) == 799 and {p["clip_id"] for p in parent} <= allowed, "Parent ID/count gate")

    observations, by_video, warmup = [], {v: [] for v in allowed}, []
    with sources["raw_ball"].open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            vid = row["video_id"]
            if vid is None:
                warmup.append(row)
                continue
            require(vid in allowed and vid not in protected, "Raw payload contains non-allowed video")
            obs = map_raw(row, native[vid], len(by_video[vid]))
            by_video[vid].append(obs)
            observations.append(obs)
    require(len(warmup) == 1 and warmup[0] == {"detection": None, "height": 288, "input_frame_id": 0, "video_id": None, "width": 512}, "Unexpected warmup row")
    require(len(observations) == 19778 and all(len(by_video[v]) == native[v]["frame_count"] for v in allowed), "Raw sequence incomplete")

    candidates, membership, targets = [], [], []
    identities = set()
    for vid in sorted(allowed):
        m = native[vid]
        for c in sorted(first[vid], key=lambda x: x["candidate_native_frame"]):
            f = c["candidate_native_frame"]
            key = vid, f
            require(key not in identities and key in q_index, "Candidate duplicate/missing qualification")
            identities.add(key)
            input_f = c["candidate_input_frame"]
            require(type(input_f) is int and 0 <= input_f < len(by_video[vid]), "Candidate input frame outside raw sequence")
            obs, q = by_video[vid][input_f], q_index[key]
            check_center(c, obs, m)
            det = obs["detection"]
            require(q["raw_input_frame"] == input_f and q["raw_detection_source_frame"] == f and
                    q["native_pts_seconds"] == m["pts_seconds"][f] and q["raw_center_detection"] == det and
                    q["camera_family"] == m["camera_family"] and (q["width"], q["height"]) == (m["width"], m["height"]), "Qualification/center identity differs")
            member = key in p_index
            require(member == (c["reason"] == "emit") and c["reason"] in ("emit", "minimum_gap"), "First qualification/parent membership mismatch")
            if member:
                p = p_index[key]
                require((p["x"], p["y"], p["pts_seconds"]) == (det["x"], det["y"], m["pts_seconds"][f]), "Parent exact XY/PTS changed")
            cid = f"{vid}:{f}"
            candidates.append({"candidate_id": cid, "video_id": vid, "native_frame": f,
                "native_pts_seconds": m["pts_seconds"][f], "width": m["width"], "height": m["height"],
                "center_observation": {"input_frame": input_f, **det}, "availability": availability(c, m)})
            membership.append({"candidate_id": cid, "video_id": vid, "native_frame": f,
                "camera_family": m["camera_family"], "p1_parent_member": member,
                "first_qualification_selection_record": c,
                "use": "Grouping/selection audit metadata only; forbidden as model features"})
            target = center_target(q)
            targets.append({"candidate_id": cid, "video_id": vid, "native_frame": f,
                "center_target": target, "center_training_eligible": target >= 0,
                "frozen_center_qualification": q,
                "use": "Center supervision only; no window qualification or full-timestep supervision inferred"})
    require(len(candidates) == 921 and identities == set(q_index) and set(p_index) <= identities, "Candidate set/count mismatch")
    require(sum(m["p1_parent_member"] for m in membership) == 799, "Parent members differ")
    qualification_counts = Counter(q["qualification"] for q in qualifications)
    require(qualification_counts == Counter({"table_contact": 472, "racket_hit": 169, "background_provisional": 117,
        "reserved_boundary": 84, "excluded_unknown_center": 68, "excluded_table_racket_overlap": 11}), "Frozen center qualification counts differ")
    require(all(set(c) == RUNTIME_CANDIDATE_KEYS for c in candidates) and
            all(set(o) == RUNTIME_OBSERVATION_KEYS for o in observations), "Runtime evidence schema contains unexpected metadata/labels")

    folds = [{"fold_id": i, "held_out_family": family,
              "train_video_ids": sorted(v for v, g in video_groups.items() if g != family),
              "held_out_video_ids": sorted(v for v, g in video_groups.items() if g == family)}
             for i, family in enumerate(sorted(set(video_groups.values())))]
    validate_folds(folds, video_groups)
    jsonl(out / "runtime/candidates.jsonl", candidates)
    jsonl(out / "runtime/observations.jsonl", observations)
    save(out / "runtime/videos.json", {"schema": "native121_observation_index.v1", "clips": [
        {k: native[v][k] for k in ("clip_id", "path", "width", "height", "frame_count", "media_sha256", "pts_seconds", "source_pts_gaps")}
        for v in sorted(allowed)], "ch1_tail": "Last native frame has no centered observation in existing stream; never padded/interpolated here"})
    jsonl(out / "metadata/candidate_membership.jsonl", membership)
    save(out / "metadata/video_groups.json", video_groups)
    jsonl(out / "training/center_targets.jsonl", targets)
    save(out / "splits/lofo_by_video.json", {"schema": "native121_source_lofo.v1", "folds": folds,
        "restriction": "Fit transforms/normalization/weights only on each fold's train videos; held-out videos cannot enter fitting or selection",
        "model_training_not_authorized_by_this_artifact": True})
    for src, dest in ((sources["raw_ball"], "raw/probe_raw_ball.jsonl"),
                      (sources["label_timeline"], "training/timeline.json"),
                      (sources["p1_predictions"], "metadata/parent_native_predictions.json"),
                      (protocol_path, "source/upstream_dataset_protocol.json"),
                      (Path(__file__), "source/build_candidate_reservoir.py")):
        (out / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, out / dest)
        require(sha(src) == sha(out / dest), "Copied source identity differs")
    save(out / "source/verified_inputs.json", verified)

    # Independent artifact reload: identity joins, raw mapping, grouping and
    # labels are checked from bytes written, not only in-memory counters.
    def read_lines(path):
        with path.open(encoding="utf-8") as f:
            return [json.loads(line) for line in f]
    read_c = read_lines(out / "runtime/candidates.jsonl")
    read_o = read_lines(out / "runtime/observations.jsonl")
    read_t = read_lines(out / "training/center_targets.jsonl")
    require({r["candidate_id"] for r in read_c} == {r["candidate_id"] for r in read_t} and len(read_c) == len(read_t) == 921,
            "Artifact candidate/target join mismatch")
    require(all(set(r) == RUNTIME_CANDIDATE_KEYS for r in read_c), "Artifact runtime label leak")
    written_o = unique_index(read_o, lambda o: (o["video_id"], o["input_frame"]), "written observation")
    for c in read_c:
        o = written_o[c["video_id"], c["center_observation"]["input_frame"]]
        require(o["native_frame"] == c["native_frame"] and o["native_pts_seconds"] == c["native_pts_seconds"] and
                o["detection"] == {k: c["center_observation"][k] for k in ("x", "y", "conf")}, "Written center/raw identity mismatch")
    validate_folds(load(out / "splits/lofo_by_video.json")["folds"], load(out / "metadata/video_groups.json"))
    require(sha(out / "training/timeline.json") == sha(sources["label_timeline"]), "Written full timeline differs")
    for row in verified:
        require(sha(sources[row["name"]]) == row["sha256"], "Source changed during build")
    log("Self-audit passed: candidate/target join, raw centers, source families, timeline and source hashes.")
    summary = {"schema": "candidate_reservoir_summary.v1", "completed": True,
        "videos": 121, "native_frames": 19778, "raw_rows_including_warmup": 19779,
        "runtime_observation_rows": len(observations), "padding_rows": 121,
        "nonpadding_observation_slots": len(observations) - 121,
        "candidates": 921, "parent_members": 799, "not_emitted_minimum_gap": 122,
        "center_qualification_counts": dict(qualification_counts), "center_eligible": 758,
        "availability": {"process_frame_recorded_media_time": 914, "finish_only_exact_media_time_unknown": 7},
        "camera_families": 10, "lofo_folds": 10,
        "source_dataset_protocol_sha256": INPUT_PROTOCOL_SHA,
        "code_sha256": sha(Path(__file__)), "independent_artifact_reload": "passed",
        "data_leakage_boundary": "Runtime observations/candidates contain no targets, group or parent selection fields; separate metadata and training paths are not model inputs",
        "training_interfaces": {"center": "training/center_targets.jsonl: frozen center qualification only, no new context eligibility",
            "full_timestep": "training/timeline.json: unchanged 121 native intervals/unknown; separate target construction remains to be frozen"},
        "not_done": ["No final two-head input or 45-dimensional feature matrix", "No normalization/model training/scoring",
            "No 3D evidence or new candidate generation", "No cooldown repair or online latency guarantee",
            "921 is the current 2D anchor subset, not coverage of all true contacts"],
        "model_runs": 0, "training_runs": 0, "scoring_runs": 0, "ssh": 0,
        "protected_payloads_read": 0, "local_only": ["runtime/", "metadata/", "training/", "raw/", "splits/"],
        "shareable": ["summary.json", "manifest.json", "run_status.json", "synthetic_checks.json", "source/verified_inputs.json"]}
    save(out / "summary.json", summary)
    files = [{"path": p.relative_to(out).as_posix(), "bytes": p.stat().st_size, "sha256": sha(p)}
             for p in sorted(out.rglob("*")) if p.is_file() and p.name not in {"manifest.json", "run_status.json", "stdout.log"}]
    save(out / "manifest.json", {"schema": "candidate_reservoir_manifest.v1", "files": files,
        "inputs": verified, "source_dataset_protocol_sha256": INPUT_PROTOCOL_SHA,
        "not_in_manifest": ["stdout.log and run_status.json continue until process completion"]})
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace-root", type=Path, default=Path(__file__).resolve().parents[3])
    ap.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "runs/reservoir_v001")
    a = ap.parse_args()
    require(not a.output.exists(), "Output reuse prohibited; failed runs must be retained")
    a.output.mkdir(parents=True)
    start = time.perf_counter()
    status = {"schema": "candidate_reservoir_run.v1", "completed": False, "exit_code": 1,
              "started_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
              "code_sha256": sha(Path(__file__)), "executor": "/root/coverage19_b"}
    with (a.output / "stdout.log").open("w", encoding="utf-8") as stream:
        def log(message):
            print(message, flush=True)
            stream.write(message + "\n")
            stream.flush()
        try:
            checks = synthetic_checks()
            save(a.output / "synthetic_checks.json", checks)
            log(f"Synthetic failure-path checks passed: {len(checks['checks'])}.")
            summary = build(a.workspace_root.resolve(), a.output.resolve(), log)
            log(json.dumps({k: summary[k] for k in ("videos", "native_frames", "candidates", "parent_members", "not_emitted_minimum_gap", "center_eligible", "lofo_folds")}, ensure_ascii=False))
            status.update(completed=True, exit_code=0, manifest_sha256=sha(a.output / "manifest.json"),
                          summary_sha256=sha(a.output / "summary.json"))
        except BaseException as error:
            status["error"] = f"{type(error).__name__}: {error}"
            status["traceback"] = traceback.format_exc()
            log(status["traceback"])
        finally:
            status["wall_seconds"] = time.perf_counter() - start
            status["finished_utc"] = datetime.now(timezone.utc).isoformat()
            save(a.output / "run_status.json", status)
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
