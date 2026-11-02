"""Read-only attribution of the sealed development121 temporal outcome ledger.

No video, mixed154 labels, raw detector cache, inference, scoring, or threshold scan.
The existing 40 ms protocol value is descriptive only; timestamps are native PTS.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "experiments/20261103_annotation_reuse"
PREP = SOURCE / "runs/reuse_prepare_v001"
EVAL = SOURCE / "runs/reuse_evaluation_v001"
EPS = 1e-9
ANCHORS = {
    SOURCE / "analysis/protocol_v001.json": "266af878dfe328fccbef938d6f1995b83173abf3b679c2d1701106b54d816ad0",
    PREP / "seal.json": "2c6c40850d65b96be9942e1184db781c10acf91c97510f75294d978e75c1a6c5",
    EVAL / "report.json": "819e9ea9a39f8af62d3e032f0af7827ea28b464d36d06aea6bea8ea304ebc833",
}
MAIN_ORDER = ["same_event_redundancy", "strict_racket_interval_overlap",
              "near_table_interval_40ms", "no_explicit_event_support"]
LIMITS = [
    "FP means unmatched under the sealed provisional source-completion protocol, not expert-verified physical false contact.",
    "Temporal overlap with an accepted racket_hit label does not visually establish that the prediction is a racket hit.",
    "The original 40ms value is a fixed diagnostic; no threshold was searched, selected, or proposed for runtime filtering.",
    "Unknown exclusions and acquisition gaps remain as sealed; unknown outputs are not classified as false positives.",
    "Source-completion claims are not an independent guarantee of no missed events; no new video review was performed.",
    "Distance summaries do not cross camera clips; native PTS are used directly, without a fixed-FPS conversion.",
    "No causal detector-quality, off-table, static-object, or model-feature claim can be established by this temporal ledger alone.",
]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def identity(row):
    return row["clip_id"], row["native_frame_id"]


def signed_distance(t, interval):
    a, b = interval
    return t - a if t < a else t - b if t > b else 0.0


def quantiles(values):
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"count": 0}
    def at(p):
        x = (len(values) - 1) * p
        lo = int(x)
        hi = min(lo + 1, len(values) - 1)
        return values[lo] + (values[hi] - values[lo]) * (x - lo)
    return {"count": len(values), "min": values[0], "p25": at(.25),
            "median": at(.5), "p75": at(.75), "p90": at(.9), "max": values[-1]}


def aggregate(rows):
    tags = Counter(tag for r in rows for tag in r["tags"])
    return {
        "count": len(rows),
        "main_categories": {k: sum(r["main_category"] == k for r in rows) for k in MAIN_ORDER},
        "overlapping_tags": dict(sorted(tags.items())),
        "40ms_assessments": dict(Counter(r["assessment_40ms"] for r in rows)),
        "nearest_table_coverage_strict": dict(Counter(r["nearest_table_coverage_strict"] for r in rows)),
        "near_table40ms_coverage_strict": dict(Counter(r["nearest_table_coverage_strict"] for r in rows if "near_table_interval_40ms" in r["tags"])),
        "table_interval_absolute_gap_seconds": quantiles(r["nearest_table"]["absolute_gap_seconds"] if r["nearest_table"] else None for r in rows),
        "racket_interval_absolute_gap_seconds": quantiles(r["nearest_racket"]["absolute_gap_seconds"] if r["nearest_racket"] else None for r in rows),
        "unknown_interval_absolute_gap_seconds": quantiles(r["nearest_unknown"]["absolute_gap_seconds"] if r["nearest_unknown"] else None for r in rows),
    }


def run(run_name):
    check(run_name.startswith("error_") and "/" not in run_name and "\\" not in run_name, "invalid run name")
    out = EXP / "runs" / run_name
    check(not out.exists(), "run directory exists; use a fresh name")
    verified = []
    def verify(path, expected, basis):
        actual = sha(path)
        check(actual == expected, f"SHA mismatch: {path}")
        verified.append({"path": path.relative_to(ROOT).as_posix(), "sha256": actual, "basis": basis})

    for p, expected in ANCHORS.items():
        verify(p, expected, "pinned sealed source anchor")
    protocol = read(SOURCE / "analysis/protocol_v001.json")
    seal, report = read(PREP / "seal.json"), read(EVAL / "report.json")
    check(report["protocol_sha256"] == seal["protocol_sha256"] == ANCHORS[SOURCE / "analysis/protocol_v001.json"], "protocol anchor link")
    check(report["prepare_seal_sha256"] == ANCHORS[PREP / "seal.json"], "prepare seal link")
    for name in ("development", "protected_ids", "native_index", "evaluator"):
        src = protocol["source_inputs"][name]
        verify(ROOT / src["path"], src["sha256"], "frozen protocol input")
    for name, expected in seal["output_sha256"].items():
        verify(PREP / name, expected, "prepare seal")
    for name, expected in report["output_sha256"].items():
        verify(EVAL / name, expected, "sealed evaluation report")

    allowed = read(ROOT / protocol["source_inputs"]["development"]["path"])
    protected = read(ROOT / protocol["source_inputs"]["protected_ids"]["path"])
    ids, protected_ids = set(allowed["video_ids"]), set(protected["video_ids"])
    check(len(ids) == 121 and len(protected_ids) == 33 and not ids & protected_ids, "ID partition")
    timeline = read(PREP / "timeline.json")
    clips = {c["clip_id"]: c for c in timeline["clips"]}
    native = {c["clip_id"]: c for c in read(ROOT / protocol["source_inputs"]["native_index"]["path"])["clips"]}
    check(set(clips) == ids == set(native) and len(timeline["clips"]) == 121, "121-only timeline/native IDs")
    check(timeline["protocol_sha256"] == seal["protocol_sha256"], "timeline protocol link")
    for cid, c in clips.items():
        check(c["pts_seconds"] == native[cid]["pts_seconds"] and c["frame_count"] == native[cid]["frame_count"], f"native timeline {cid}")
        check(c["camera_family"] == native[cid]["camera_family"], f"camera family {cid}")
        states = [None] * c["frame_count"]
        for part in c["partition"]:
            a, b = part["frame_interval"]
            for f in range(a, b + 1):
                check(states[f] is None, "overlapping partition")
                states[f] = part["state"]
        check(all(x in ("unknown", "evaluable") for x in states), "complete partition")
        c["_states"] = states
        for event in c["events"]:
            a, b = event["frame_interval"]
            check(event["pts_interval_seconds"] == [c["pts_seconds"][a], c["pts_seconds"][b]], "event native endpoint mismatch")
            check(all(x == "evaluable" for x in states[a:b+1]), "accepted event reaches unknown")

    tol = protocol["evaluation"]["diagnostic_seconds"]
    check(tol == .04, "diagnostic protocol changed")
    preds = {a: read(EVAL / a / "native_predictions.json") for a in ("P1", "conditional_release")}
    results = {a: {s: read(EVAL / a / (s + ".json")) for s in ("strict", "tolerance40ms")} for a in preds}
    comparison = read(EVAL / "comparison_details.json")
    input_seal = read(EVAL / "input_seal.json")
    check(input_seal["prediction_sha256"] == protocol["frozen_prediction_hashes"] == report["input_hashes"], "raw prediction provenance link")
    lookup = {a: {identity(p): p for p in ps} for a, ps in preds.items()}
    for arm, ps in preds.items():
        check(len(lookup[arm]) == len(ps), "duplicate native frame")
        check({p["clip_id"] for p in ps} <= ids, "prediction outside allowed IDs")
        for p in ps:
            check(p["pts_seconds"] == clips[p["clip_id"]]["pts_seconds"][p["native_frame_id"]], "prediction native PTS")
        for stage, res in results[arm].items():
            check(res["tolerance_seconds"] == (0 if stage == "strict" else tol), "tolerance mismatch")
            check({p["clip_id"] for p in res["per_clip"]} == ids, "result clip IDs")
            check({identity(p): {k: p[k] for k in preds[arm][0]} for p in res["event_outcomes"]} == lookup[arm], "outcomes differ from native predictions")
    parent_preserved = all(lookup["conditional_release"].get(k) == v for k, v in lookup["P1"].items())
    added = set(lookup["conditional_release"]) - set(lookup["P1"])
    check(parent_preserved and len(preds["P1"]) == 799 and len(added) == 56, "799 originals not preserved exactly")
    for stage in ("strict", "tolerance40ms"):
        check({identity(p) for p in comparison[stage]["added_outputs"]} == added, "comparison additions mismatch")

    def nearest(t, events):
        if not events:
            return None
        distances = [(abs(signed_distance(t, e["pts_interval_seconds"])), e) for e in events]
        distance = min(x[0] for x in distances)
        tied = [e for d, e in distances if abs(d-distance) <= EPS]
        return {"absolute_gap_seconds": distance, "events": [{"event_id": e["event_id"],
            "frame_interval": e.get("frame_interval"), "pts_interval_seconds": e["pts_interval_seconds"],
            "signed_gap_seconds": signed_distance(t, e["pts_interval_seconds"])} for e in tied]}

    rows = {}
    assessments = {}
    for arm in preds:
        assessments[arm] = {stage: {identity(r): r for r in results[arm][stage]["event_outcomes"]} for stage in results[arm]}
        inverse = defaultdict(list)
        for eid, pids in results[arm]["strict"]["matching"]["adjacency"].items():
            for pid in pids:
                inverse[pid].append(eid)
        event_owner = {p["event_id"]: p["prediction_id"] for p in results[arm]["strict"]["matching"]["pairs"]}
        event_owner40 = {p["event_id"]: p["prediction_id"] for p in results[arm]["tolerance40ms"]["matching"]["pairs"]}
        arm_rows = []
        for p in results[arm]["strict"]["event_outcomes"]:
            cid, frame = identity(p)
            c, t = clips[cid], p["pts_seconds"]
            tables = [e for e in c["events"] if e["kind"] == "table_contact"]
            rackets = [e for e in c["events"] if e["kind"] == "racket_hit"]
            unknown = [{"event_id": f"partition_{i}", "frame_interval": part["frame_interval"],
                        "pts_interval_seconds": [c["pts_seconds"][part["frame_interval"][0]], c["pts_seconds"][part["frame_interval"][1]]]} for i, part in enumerate(c["partition"]) if part["state"] == "unknown"]
            unknown += [{"event_id": f"acquisition_gap_{i}", "pts_interval_seconds": g.get("pts_interval_seconds", g.get("time_interval_seconds"))} for i, g in enumerate(c["unknown_time_gaps"])]
            near_t, near_r, near_u = nearest(t, tables), nearest(t, rackets), nearest(t, unknown)
            if near_t:
                for e in near_t["events"]:
                    e["strict_matched_prediction_id"] = event_owner.get(e["event_id"])
                    e["40ms_matched_prediction_id"] = event_owner40.get(e["event_id"])
                covered = [e["strict_matched_prediction_id"] is not None for e in near_t["events"]]
                nearest_coverage = "all_already_matched" if all(covered) else "none_already_matched" if not any(covered) else "mixed_tied_nearest_events"
            else:
                nearest_coverage = "no_accepted_table_event_in_clip"
            strict_table = [e["event_id"] for e in tables if e["frame_interval"][0] <= frame <= e["frame_interval"][1]]
            strict_racket = [e["event_id"] for e in rackets if e["frame_interval"][0] <= frame <= e["frame_interval"][1]]
            eligible = inverse[p["prediction_id"]]
            redundant = p["assessment"] == "fp_in_evaluable_range" and bool(eligible)
            near_table = bool(near_t and EPS < near_t["absolute_gap_seconds"] <= tol + EPS)
            near_racket = bool(near_r and EPS < near_r["absolute_gap_seconds"] <= tol + EPS)
            a40 = assessments[arm]["tolerance40ms"][identity(p)]["assessment"]
            tags = []
            for tag, value in (("strict_table_interval_overlap", strict_table), ("strict_racket_interval_overlap", strict_racket),
                               ("same_event_redundancy", redundant), ("near_table_interval_40ms", near_table),
                               ("near_racket_interval_40ms", near_racket), ("40ms_tp", a40 == "tp"),
                               ("near_table40ms_already_covered_strict", near_table and nearest_coverage == "all_already_matched"),
                               ("near_table40ms_uncovered_strict", near_table and nearest_coverage == "none_already_matched"),
                               ("40ms_unknown_excluded", a40 == "unknown_excluded")):
                if value:
                    tags.append(tag)
            main = "same_event_redundancy" if redundant else "strict_racket_interval_overlap" if strict_racket else "near_table_interval_40ms" if near_table else "no_explicit_event_support"
            arm_rows.append({**p, "arm": arm, "is_added": identity(p) in added and arm == "conditional_release",
                "camera_family": c["camera_family"], "main_category": main if p["assessment"] == "fp_in_evaluable_range" else "not_fp",
                "tags": tags, "assessment_40ms": a40, "strict_table_event_ids": strict_table,
                "strict_racket_event_ids": strict_racket, "strict_admissible_table_event_ids": eligible,
                "nearest_table_coverage_strict": nearest_coverage,
                "competing_matched_prediction_ids": {e: event_owner[e] for e in eligible if e in event_owner},
                "nearest_table": near_t, "nearest_racket": near_r, "nearest_unknown": near_u})
        rows[arm] = arm_rows

    parent_fp = [r for r in rows["P1"] if r["assessment"] == "fp_in_evaluable_range"]
    added_fp = [r for r in rows["conditional_release"] if r["assessment"] == "fp_in_evaluable_range" and r["is_added"]]
    parent_tp = [r for r in rows["P1"] if r["assessment"] == "tp"]
    added_rows = [r for r in rows["conditional_release"] if r["is_added"]]
    check((len(parent_fp), len(added_fp), len(parent_tp)) == (247, 26, 498), "source totals changed")
    unknown_counts = {a: {s: sum(p["assessment"] == "unknown_excluded" for p in r["event_outcomes"]) for s,r in rs.items()} for a,rs in results.items()}
    parent_changes = {s: [{"clip_id": k[0], "native_frame_id": k[1], "before": p["assessment"], "after": assessments["conditional_release"][s][k]["assessment"]} for k,p in assessments["P1"][s].items() if p["assessment"] != assessments["conditional_release"][s][k]["assessment"]] for s in ("strict", "tolerance40ms")}
    for stage in parent_changes:
        check(len(parent_changes[stage]) == len(comparison[stage]["old_assessment_changes"]), "parent assessment changes mismatch")
    by_family = []
    for family in sorted({c["camera_family"] for c in clips.values()}):
        pf = [r for r in parent_fp if r["camera_family"] == family]
        af = [r for r in added_fp if r["camera_family"] == family]
        tp = [r for r in parent_tp if r["camera_family"] == family]
        by_family.append({"camera_family": family, "clips": sum(c["camera_family"] == family for c in clips.values()),
                          "parent_fp": aggregate(pf), "added_fp": aggregate(af),
                          "parent_tp": len(tp), "parent_tp_strict_racket_overlap": sum(bool(r["strict_racket_event_ids"]) for r in tp),
                          "parent_tp_racket_gap_seconds": quantiles(r["nearest_racket"]["absolute_gap_seconds"] if r["nearest_racket"] else None for r in tp)})
    # All added outputs are retained, including TP/unknown, to prevent FP-only diagnosis.
    summary = {
        "schema": "sealed_native_error_inventory.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "121 allowed development videos; provisional source-completion evaluation", "diagnostic_seconds": tol,
        "main_category_precedence": MAIN_ORDER, "main_category_definition": {
            "same_event_redundancy": "strict FP has an admissible accepted table event already assigned by the sealed maximum matching",
            "strict_racket_interval_overlap": "native frame is inside an accepted racket_hit interval, after redundancy precedence",
            "near_table_interval_40ms": "outside every accepted table interval, nearest native PTS endpoint distance > 0 and <= frozen 0.04 s; after earlier categories",
            "no_explicit_event_support": "none of the prior conditions; not proof that the original annotations missed or ruled out a physical event"},
        "nearest_table_coverage_definition": "Use existing strict maximum-matching ownership within the same arm, retaining every equally nearest event. Already covered means duplicate suspicion, not recoverable TP; uncovered plus 40ms TP is a timing discrepancy under the fixed diagnostic, not visual confirmation.",
        "input_validation": {"status": "passed", "allowed_ids": 121, "protected_ids_read_only_for_exclusion": 33,
            "protected_content_records_read": 0, "mixed154_labels_read": False, "native_pts_exact_identity": True,
            "protocol_sha256": seal["protocol_sha256"], "timeline_sha256": sha(PREP / "timeline.json"), "verified_files": verified},
        "parent799_preservation": {"status": "passed", "all_original_rows_exactly_equal": parent_preserved,
            "parent_count": 799, "candidate_count": len(preds["conditional_release"]), "added_count": len(added),
            "duplicate_native_frames": 0, "original_assessment_changes": parent_changes},
        "unknown_exclusions_unchanged": unknown_counts,
        "parent_fp": aggregate(parent_fp), "added_fp": aggregate(added_fp),
        "added56_assessments": dict(Counter(r["assessment"] for r in added_rows)),
        "parent_tp_protection": {"count": len(parent_tp), "strict_racket_interval_overlap": sum(bool(r["strict_racket_event_ids"]) for r in parent_tp),
            "near_racket_interval_40ms_without_overlap": sum("near_racket_interval_40ms" in r["tags"] for r in parent_tp),
            "racket_interval_absolute_gap_seconds": quantiles(r["nearest_racket"]["absolute_gap_seconds"] if r["nearest_racket"] else None for r in parent_tp),
            "interpretation": "Temporal racket-label proximity is not a safe runtime rejection rule; any mechanism must protect original TPs and use inference-time evidence."},
        "by_camera_family": by_family, "limitations": LIMITS,
        "operations": {"new_visual_review": 0, "inference": 0, "ssh": 0, "scoring_reruns": 0, "labels_modified": False, "predictions_modified": False, "threshold_search": False},
    }
    out.mkdir(parents=True)
    def write(name, value):
        path = out / name
        with path.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(value, f, ensure_ascii=False, indent=2)
            f.write("\n")
    write("summary.json", summary)
    write("fp_ledger.json", {"parent247": parent_fp, "added26": added_fp})
    write("parent_tp_protection.json", parent_tp)
    write("added56_ledger.json", added_rows)
    write("input_verification.json", summary["input_validation"])
    write("run_status.json", {"status": "completed", "script_sha256": sha(Path(__file__)), "run_name": run_name,
        "created_utc": summary["created_utc"], "output_sha256": {p.name: sha(p) for p in sorted(out.glob("*.json"))},
        "command": f"C:/Users/user/AppData/Local/Programs/Python/Python313/python.exe -B {Path(__file__).relative_to(ROOT).as_posix()} --run-name {run_name}"})
    print(json.dumps({"run": out.relative_to(ROOT).as_posix(), "parent_fp": summary["parent_fp"], "added_fp": summary["added_fp"], "parent_tp_protection": summary["parent_tp_protection"], "unknown": unknown_counts}, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="error_inventory_v001")
    args = parser.parse_args()
    run(args.run_name)
