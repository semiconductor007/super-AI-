"""Count fixed candidate data qualifications; no feature fitting, training or scoring."""
from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "experiments/20261102_close_contact_release/analysis/protocol_v001.json"
REUSE = ROOT / "experiments/20261103_annotation_reuse"
EPS = 1e-9


def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def require(value, why):
    if not value:
        raise ValueError(why)


def gap(t, span):
    return max(span[0] - t, t - span[1], 0)


def stats(values):
    x = sorted(v for v in values if v is not None)
    if not x:
        return {"count": 0}
    n = len(x)
    return {"count": n, "min": x[0], "median": (x[(n-1)//2] + x[n//2])/2, "max": x[-1]}


def tally(rows):
    return {"candidates": len(rows), "center_types": dict(Counter(r["center_type"] for r in rows)),
            "provisional_qualifications": dict(Counter(r["qualification"] for r in rows)),
            "overlapping_boundary_flags": dict(Counter(f for r in rows for f in r["boundary_flags"])),
            "center_confidence": stats(r["raw_center_detection"]["conf"] for r in rows),
            "nearest_observation_before_seconds": stats(r["nearest_observation_before_seconds"] for r in rows),
            "nearest_observation_after_seconds": stats(r["nearest_observation_after_seconds"] for r in rows),
            "missing_before": sum(r["nearest_observation_before_seconds"] is None for r in rows),
            "missing_after": sum(r["nearest_observation_after_seconds"] is None for r in rows)}


def main(run_name):
    require(run_name.startswith("type_inventory_") and "/" not in run_name and "\\" not in run_name, "invalid run name")
    out = EXP / "runs" / run_name
    require(not out.exists(), "run exists")
    verified = []
    def verify(path, expected, basis):
        actual = sha(path)
        require(actual == expected, f"SHA mismatch {path}")
        verified.append({"path": path.relative_to(ROOT).as_posix(), "sha256": actual, "basis": basis})
    release = load(RELEASE)
    verified.append({"path": RELEASE.relative_to(ROOT).as_posix(), "sha256": sha(RELEASE), "basis": "read frozen release protocol; its explicit source SHA values are checked below"})
    verify(REUSE / "analysis/protocol_v001.json", "266af878dfe328fccbef938d6f1995b83173abf3b679c2d1701106b54d816ad0", "pinned reuse protocol")
    verify(REUSE / "runs/reuse_prepare_v001/seal.json", "2c6c40850d65b96be9942e1184db781c10acf91c97510f75294d978e75c1a6c5", "pinned prepare seal")
    reuse = load(REUSE / "analysis/protocol_v001.json")
    prep = load(REUSE / "runs/reuse_prepare_v001/seal.json")
    timeline_path = REUSE / "runs/reuse_prepare_v001/timeline.json"
    verify(timeline_path, prep["output_sha256"]["timeline.json"], "sealed timeline")
    for name in ("development", "protected_ids", "native_index", "raw_ball", "first_candidates", "parent_audit_code"):
        src = release["sources"][name]
        verify(ROOT / src["path"], src["sha256"], "frozen release protocol")
    allowed = set(load(ROOT / release["sources"]["development"]["path"])["video_ids"])
    protected = set(load(ROOT / release["sources"]["protected_ids"]["path"])["video_ids"])
    require(len(allowed) == 121 and len(protected) == 33 and not allowed & protected, "ID split")
    native = {c["clip_id"]: c for c in load(ROOT / release["sources"]["native_index"]["path"])["clips"]}
    timeline = {c["clip_id"]: c for c in load(timeline_path)["clips"]}
    candidates = load(ROOT / release["sources"]["first_candidates"]["path"])
    require(set(native) == set(timeline) == set(candidates) == allowed, "121 identity")
    # Runtime source is only inspected/hashed, never imported or executed.
    runtime = ROOT / "experiments/20261102_research_foundation/versions/v001/participant/pingpang/participant"
    for name in ("official_reference.py", "ball_detector.py"):
        verified.append({"path": (runtime/name).relative_to(ROOT).as_posix(), "sha256": sha(runtime/name), "basis": "source provenance for ch1 middle-frame coordinate ownership, not a model execution"})
    raw = defaultdict(dict)
    warmup = 0
    with (ROOT / release["sources"]["raw_ball"]["path"]).open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["video_id"] is None:
                warmup += 1
                continue
            require(r["video_id"] in allowed, "raw record outside allowed121")
            require(r["input_frame_id"] not in raw[r["video_id"]], "duplicate raw input")
            raw[r["video_id"]][r["input_frame_id"]] = r
    require(set(raw) == allowed and warmup == 1, "raw ID/warmup identity")
    margin = reuse["evaluation"]["diagnostic_seconds"]
    require(margin == .04, "fixed existing diagnostic value")
    rows = []
    raw_quality = Counter()
    event_coverage = defaultdict(set)
    for cid in sorted(allowed):
        c, n = timeline[cid], native[cid]
        pts, count = n["pts_seconds"], n["frame_count"]
        require(pts == c["pts_seconds"] and count == c["frame_count"], "native timeline")
        require(set(raw[cid]) == set(range(count)), "raw input sequence")
        states = [None] * count
        for part in c["partition"]:
            a,b = part["frame_interval"]
            for f in range(a,b+1):
                require(states[f] is None, "partition overlap")
                states[f] = part["state"]
        require(all(states), "partition completeness")
        events = c["events"]
        unknown = [[pts[a], pts[b]] for p in c["partition"] if p["state"] == "unknown" for a,b in [p["frame_interval"]]]
        acquisition = [g.get("pts_interval_seconds", g.get("time_interval_seconds")) for g in c["unknown_time_gaps"]]
        observations = {}
        for input_id, r in raw[cid].items():
            require((r["width"],r["height"]) == (n["width"],n["height"]), "raw dimensions")
            raw_quality["input_records"] += 1
            if input_id == 0:
                raw_quality["padding_records_discarded"] += 1
                continue
            # BallDetector ch1 belongs to the middle frame, not the input frame.
            source_frame = input_id - 1
            raw_quality["mapped_source_frame_records"] += 1
            det = r["detection"]
            if det is None:
                raw_quality["mapped_null_detections"] += 1
                continue
            finite = all(math.isfinite(det[k]) for k in ("x","y","conf"))
            in_bounds = finite and 0 <= det["x"] < r["width"] and 0 <= det["y"] < r["height"] and 0 <= det["conf"] <= 1
            raw_quality["mapped_finite_detections" if finite else "mapped_nonfinite_detections"] += 1
            raw_quality["mapped_in_bounds_detections" if in_bounds else "mapped_out_of_bounds_detections"] += 1
            if finite and in_bounds:
                observations[source_frame] = det
        obs_frames = sorted(observations)
        seen = set()
        for can in candidates[cid]:
            f = can["candidate_native_frame"]
            input_id = can["candidate_input_frame"]
            t = pts[f]
            require(f not in seen, "duplicate candidate center")
            seen.add(f)
            require(input_id == f+1 and can["candidate_native_pts"] == t, "candidate source frame and PTS identity")
            require(f in observations and raw[cid][input_id]["detection"] == observations[f], "candidate raw center identity")
            table = [e for e in events if e["kind"] == "table_contact" and e["frame_interval"][0] <= f <= e["frame_interval"][1]]
            racket = [e for e in events if e["kind"] == "racket_hit" and e["frame_interval"][0] <= f <= e["frame_interval"][1]]
            center_type = "unknown" if states[f] == "unknown" else "table_racket_overlap" if table and racket else "table_contact" if table else "racket_hit" if racket else "non_event_center"
            for e in table+racket:
                event_coverage[e["kind"]].add(e["event_id"])
            flags = []
            if any(gap(t,s) <= margin+EPS for s in unknown):
                flags.append("within40ms_unknown_partition")
            if any(gap(t,s) <= margin+EPS for s in acquisition):
                flags.append("within40ms_acquisition_gap")
            if min(t-pts[0],pts[-1]-t) <= margin+EPS:
                flags.append("within40ms_clip_boundary")
            if center_type == "non_event_center" and any(gap(t,e["pts_interval_seconds"]) <= margin+EPS for e in events):
                flags.append("within40ms_event_boundary")
            opposite = racket if center_type == "table_contact" else table
            opposite_kind = "racket_hit" if center_type == "table_contact" else "table_contact"
            if center_type in ("table_contact","racket_hit") and any(e["kind"] == opposite_kind and gap(t,e["pts_interval_seconds"]) <= margin+EPS for e in events):
                flags.append("within40ms_opposite_type_interval")
            qualification = "excluded_unknown_center" if center_type == "unknown" else "excluded_table_racket_overlap" if center_type == "table_racket_overlap" else "reserved_boundary" if flags else "background_provisional" if center_type == "non_event_center" else center_type
            i = bisect_left(obs_frames,f)
            before = obs_frames[i-1] if i > 0 else None
            after = obs_frames[i+1] if i+1 < len(obs_frames) else None
            # This is a provenance/qualification ledger, not a feature matrix.
            rows.append({"clip_id": cid, "camera_family": c["camera_family"], "native_frame": f,
                "native_pts_seconds": t, "raw_input_frame": input_id, "raw_detection_source_frame": input_id-1,
                "raw_center_detection": observations[f], "width": n["width"], "height": n["height"],
                "center_type": center_type, "qualification": qualification, "boundary_flags": flags,
                "table_event_ids": [e["event_id"] for e in table], "racket_event_ids": [e["event_id"] for e in racket],
                "nearest_observation_before_seconds": None if before is None else t-pts[before],
                "nearest_observation_after_seconds": None if after is None else pts[after]-t,
                "context_window_eligibility": "not_yet_fixed; window-level unknown/gap/truncation qualification remains required"})
    require(len(rows) == 921, "fixed candidate count")
    by_family = [{"camera_family": family, "clip_count": sum(c["camera_family"] == family for c in timeline.values()), **tally([r for r in rows if r["camera_family"] == family])} for family in sorted({c["camera_family"] for c in timeline.values()})]
    folds = []
    for group in by_family:
        family = group["camera_family"]
        train = [r for r in rows if r["camera_family"] != family]
        val = [r for r in rows if r["camera_family"] == family]
        train_counts, val_counts = Counter(r["qualification"] for r in train), Counter(r["qualification"] for r in val)
        classes = ("table_contact","racket_hit","background_provisional")
        folds.append({"validation_family": family, "train_family_count": 9, "train_class_support": {k:train_counts[k] for k in classes}, "validation_class_support": {k:val_counts[k] for k in classes}, "training_all_three_present": all(train_counts[k] for k in classes), "validation_all_three_present": all(val_counts[k] for k in classes), "status": "feasibility_only_not_a_frozen_training_schedule"})
    summary = {"schema":"fixed_candidate_type_data_inventory.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope":"121 allowed videos; fixed921 qualifying P1 candidates; conditional candidate classification only", "verified_inputs":verified,
        "frame_mapping":{"raw_input_f_detection_source_frame":"f-1, ch1 middle-frame lag; discard each video f=0 padding", "candidate_native_frame":"already corrected; use directly for labels and PTS", "candidate_center_detection":"rawball[candidate_input_frame], not rawball[candidate_native_frame]", "center_identity_checks":921, "final_native_frame_missing_from_raw_observations_per_clip":True, "video_id_null_warmup_rows_ignored":warmup},
        "raw_quality":dict(raw_quality), "summary":tally(rows), "by_camera_family":by_family,
        "candidate_event_interval_coverage":{"accepted_events":dict(Counter(e["kind"] for c in timeline.values() for e in c["events"])), "events_with_any_fixed_candidate_center":{k:len(v) for k,v in event_coverage.items()}, "not_a_new_score":"center support count only, no matching or event metric"},
        "leave_one_camera_family_out_support":folds, "conservative_center_audit_policy":{"margin_seconds":margin,"origin":"existing frozen 40ms diagnostic; no search; audit reservation only, not a runtime algorithm parameter or final training choice", "precedence":["unknown center","both table and racket","known center near unknown/acquisition/clip/event/opposite-type boundary","single type or provisional background"], "background":"source-declared known non-event center, outside all reserved boundaries; not expert-certified true background", "window_requirement":"No context window chosen. Training remains blocked until window/lifecycle contract and full-window qualification are frozen."},
        "leakage_policy":{"candidate_membership":"fixed legacy P1 candidate generator remains a selection condition; claims limited to these candidates", "feature_allowlist":"raw aligned x,y,conf,finite/availability masks,native observation/availability PTS,width,height and derivatives from them only", "forbidden_features":["parent_selected","source","e03_score","reason","branch","independent_branch","last_emit_input_before","gap_input_frames","elapsed_seconds_from_last_emit","need_future","phase","at_input_frame","annotation/GT fields","clip_id","camera_family"]},
        "operations":{"new_inference":0,"training":0,"fitted_parameters":0,"scoring":0,"new_video_review":0,"ssh":0,"mixed154_labels_read":False,"protected_content_records_read":0}}
    out.mkdir(parents=True)
    def save(name,value):
        with (out/name).open("x",encoding="utf-8",newline="\n") as f:
            json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
    save("summary.json",summary)
    save("candidate_qualification.json",rows)
    with (out/"type_data_inventory.py").open("xb") as f:
        f.write(Path(__file__).read_bytes())
    save("run_status.json",{"status":"completed_data_qualification_only","script_sha256":sha(Path(__file__)),"output_sha256":{p.name:sha(p) for p in sorted(out.iterdir())},"command":f"C:/Users/user/AppData/Local/Programs/Python/Python313/python.exe -B {Path(__file__).relative_to(ROOT).as_posix()} --run-name {run_name}"})
    print(json.dumps({"summary":summary["summary"],"raw_quality":summary["raw_quality"],"event_support":summary["candidate_event_interval_coverage"],"families":[{"family":g["camera_family"],"candidates":g["candidates"],"center_types":g["center_types"],"qualification":g["provisional_qualifications"]} for g in by_family]},indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name",default="type_inventory_v001")
    main(parser.parse_args().run_name)
