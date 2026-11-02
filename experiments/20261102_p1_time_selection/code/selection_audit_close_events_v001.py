"""Read-only native121 close-label and existing P1 blocker diagnosis; no tuning."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

from selection_audit_v001 import FOUNDATION, HERE, evaluator, load, sha, save, stat


def bucket(value):
    return "lt10" if value < 10 else "eq10" if value == 10 else "gt10"


def label_view(event, phases):
    return {"event_id": event["event_id"], "native_interval": event["native_interval"],
            "usable_frames": event["frames"], "source_phase": phases[event["event_id"]]}


def pair_view(left, right, pts, phases):
    la, lb = left["native_interval"]
    ra, rb = right["native_interval"]
    raw_overlap = max(la, ra) <= min(lb, rb)
    usable_overlap = bool(set(left["frames"]) & set(right["frames"]))
    min_frames = min(right["frames"])-max(left["frames"])
    max_frames = max(right["frames"])-min(left["frames"])
    min_seconds = pts[min(right["frames"])]-pts[max(left["frames"])]
    max_seconds = pts[max(right["frames"])]-pts[min(left["frames"])]
    if raw_overlap:
        status = "overlapping_source_labels_separate_not_assumed_distinct_physical_events"
    elif max_frames < 10:
        status = "necessarily_lt10_given_label_intervals"
    elif min_frames < 10:
        status = "possibly_but_not_necessarily_lt10"
    else:
        status = "cannot_be_lt10_given_label_intervals"
    possible = sorted({bucket(r-l) for l in left["frames"] for r in right["frames"]})
    return {"left": label_view(left, phases), "right": label_view(right, phases),
            "source_intervals_overlap": raw_overlap, "usable_frames_overlap": usable_overlap,
            "classification": status, "minimum_possible_frame_gap": min_frames,
            "maximum_possible_frame_gap": max_frames, "possible_frame_gap_buckets": possible,
            "minimum_possible_pts_gap_seconds": min_seconds,
            "maximum_possible_pts_gap_seconds": max_seconds}


def pairs_summary(pairs):
    disjoint = [r for r in pairs if not r["source_intervals_overlap"]]
    bins = {}
    for mode in ("minimum", "maximum"):
        bins[mode] = {}
        for group in ("lt10", "eq10", "gt10"):
            rows = [r for r in disjoint if bucket(r[f"{mode}_possible_frame_gap"]) == group]
            bins[mode][group] = {"pairs": len(rows),
                "endpoint_frame_gap": stat([r[f"{mode}_possible_frame_gap"] for r in rows]),
                "corresponding_actual_pts_gap_seconds": stat([r[f"{mode}_possible_pts_gap_seconds"] for r in rows])}
    return {"adjacent_pairs": len(pairs), "source_interval_overlap_pairs_separate": len(pairs)-len(disjoint),
            "disjoint_interval_pairs": len(disjoint),
            "classification_counts": dict(Counter(r["classification"] for r in pairs)),
            "possible_bucket_combinations_disjoint": dict(Counter("|".join(r["possible_frame_gap_buckets"]) for r in disjoint)),
            "minimum_and_maximum_frame_gap_bins_disjoint": bins}


def main():
    out = HERE / "analysis/selection_close_events_v001.json"
    run = HERE / "runs/selection_audit_close_events_v001"
    if out.exists() or run.exists():
        raise FileExistsError("Preserve prior close-event diagnosis")
    args = SimpleNamespace(labels=HERE.parents[1] / "04_训练集事件标注_154段.json",
        input_manifest=FOUNDATION / "cache/native121/manifest.json",
        native_index=FOUNDATION / "cache/native121/native_index.json")
    allowed, protected, metadata, families, catalogs, signatures = evaluator.load_sources(args)
    # Only the same gated 121 records are parsed to retain the existing phase
    # metadata that the frozen scoring catalog intentionally omits.
    labels = evaluator.inventory.allowed_records(args.labels, allowed, protected, allowed | protected)
    phases = {vid: {e["event_id"]: e.get("phase") for e in labels[vid]["events"]} for vid in allowed}
    index = {r["clip_id"]: r for r in load(args.native_index)["clips"]}
    audit_path = HERE / "analysis/selection_audit_v001.json"
    audit = load(audit_path)
    assert all(audit["source_hashes"][key] == value for key, value in signatures.items())
    assert sha(HERE / "code/selection_audit_v001.py") == audit["source_hashes"]["audit_code"]
    detail_path = HERE / "runs/selection_audit_v001/qualifying_candidates.json"
    assert sha(detail_path) == audit["source_hashes"]["candidate_details"]
    details = load(detail_path)
    pred_path = FOUNDATION / "cache/server_native121_evidence_v001/S1/predictions.jsonl"
    assert sha(pred_path) == audit["source_hashes"]["S1_predictions"]
    predictions = defaultdict(set)
    for line in pred_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["video_id"] in allowed and row["video_id"] not in protected
        predictions[row["video_id"]].add(row["frame_id"])
    pairs = []
    ordered = {}
    for vid in sorted(allowed):
        events = sorted((e for e in catalogs[vid]["usable"] if e["kind"] == "landing"),
                        key=lambda e: (e["native_interval"][0], e["native_interval"][1], e["event_id"]))
        ordered[vid] = events
        for left, right in zip(events, events[1:]):
            row = pair_view(left, right, index[vid]["pts_seconds"], phases[vid])
            pairs.append({"video_id": vid, "family": families[vid], **row})
    assert sum(len(e) for e in ordered.values()) == 682
    assert len(pairs) == sum(max(0, len(e)-1) for e in ordered.values())
    blockers = []
    for missed in audit["unsupported_landing_events_with_qualifying_candidate"]:
        vid, eid = missed["video_id"], missed["event_id"]
        catalog, pts = catalogs[vid], index[vid]["pts_seconds"]
        target = next(e for e in ordered[vid] if e["event_id"] == eid)
        assert not set(target["frames"]) & predictions[vid]
        for block in missed["blocked_candidates"]:
            frame = block["blocker_frame"]
            assert frame in predictions[vid] and block["frame"] in target["frames"]
            assert 0 < block["gap_frames"] < 10
            record = next(r for r in details[vid] if r["candidate_native_frame"] == block["frame"])
            assert record["last_emit_input_before"]-1 == frame and record["reason"] == "minimum_gap"
            lands = [e for e in ordered[vid] if frame in e["frames"]]
            hits = [e for e in catalog["usable"] if e["kind"] == "racket_hit" and frame in e["frames"]]
            in_unknown = frame in catalog["unknown_frames"]
            in_source_target = target["native_interval"][0] <= frame <= target["native_interval"][1]
            if frame in target["frames"]:
                category = "same_target_usable_landing_interval"
            elif in_source_target:
                category = "same_target_source_interval_but_unknown_excluded"
            elif lands and hits:
                category = "another_landing_and_hit_overlapping_labels"
            elif lands:
                category = "another_usable_landing_interval"
            elif hits:
                category = "hit_only_interval"
            elif in_unknown:
                category = "source_unknown_interval"
            else:
                category = "outside_all_usable_contact_and_unknown_intervals_unmarked"
            distances = {e["event_id"]: min(abs(frame-f) for f in e["frames"]) for e in ordered[vid]}
            closest_distance = min(distances.values())
            closest_ids = sorted(k for k, v in distances.items() if v == closest_distance)
            nearest_target = eid in closest_ids
            first, last = min(target["frames"]), max(target["frames"])
            if frame < first:
                relative, distance_frames, distance_seconds = "before_target", first-frame, pts[first]-pts[frame]
            elif frame > last:
                relative, distance_frames, distance_seconds = "after_target", frame-last, pts[frame]-pts[last]
            else:
                relative = "inside_target_span_but_excluded_frame"
                distance_frames = min(abs(frame-f) for f in target["frames"])
                distance_seconds = min(abs(pts[frame]-pts[f]) for f in target["frames"])
            links = []
            for landing in lands:
                if landing["event_id"] == eid:
                    continue
                left, right = sorted((landing, target), key=lambda e: (e["native_interval"][0], e["native_interval"][1], e["event_id"]))
                links.append(pair_view(left, right, pts, phases[vid]))
            blockers.append({"video_id": vid, "family": families[vid], "target": label_view(target, phases[vid]),
                "blocked_qualifying_frame": block["frame"], "blocked_branch": block["branch"],
                "blocker_frame": frame, "blocker_source_pts": pts[frame],
                "actual_candidate_gap_frames": block["gap_frames"], "actual_candidate_gap_seconds": block["gap_seconds"],
                "blocker_category": category, "blocker_usable_landing_ids": [e["event_id"] for e in lands],
                "blocker_usable_hit_ids": [e["event_id"] for e in hits],
                "blocker_in_source_target_interval": in_source_target, "blocker_in_source_unknown": in_unknown,
                "target_boundary_relation": relative, "target_boundary_distance_frames": distance_frames,
                "target_boundary_distance_seconds": distance_seconds,
                "nearest_usable_landing_ids": closest_ids, "nearest_usable_landing_distance_frames": closest_distance,
                "target_is_a_nearest_usable_landing": nearest_target,
                "unadjudicated_boundary_shift_clue": bool(nearest_target and not lands and not in_source_target),
                "boundary_shift_is_confirmed_same_physical_event": False,
                "blocker_landing_to_target_interval_pairs": links})
    assert len(blockers) == 23
    save(run / "adjacent_qualified_landing_pairs.json", pairs)
    save(run / "competition_blocker_details.json", blockers)
    by_family = {}
    for family in sorted(set(families.values())):
        subset = [p for p in pairs if p["family"] == family]
        summary = pairs_summary(subset)
        by_family[family] = {key: summary[key] for key in ("adjacent_pairs", "source_interval_overlap_pairs_separate", "disjoint_interval_pairs", "classification_counts")}
    phases_count = Counter((p["left"]["source_phase"], p["right"]["source_phase"]) for p in pairs)
    by_phase = []
    for left, right in sorted(phases_count):
        subset = [p for p in pairs if (p["left"]["source_phase"], p["right"]["source_phase"]) == (left, right)]
        summary = pairs_summary(subset)
        by_phase.append({"left_phase": left, "right_phase": right, **{key: summary[key] for key in ("adjacent_pairs", "source_interval_overlap_pairs_separate", "disjoint_interval_pairs", "classification_counts")}})
    bucket_examples = {}
    for classification in sorted(set(p["classification"] for p in pairs)):
        # Deterministic identifiers only: no outcome ranking and no new evaluation sample.
        bucket_examples[classification] = [{"video_id": p["video_id"], "left_id": p["left"]["event_id"],
            "right_id": p["right"]["event_id"], "source_phases": [p["left"]["source_phase"], p["right"]["source_phase"]],
            "intervals": [p["left"]["native_interval"], p["right"]["native_interval"]],
            "possible_frame_gap": [p["minimum_possible_frame_gap"], p["maximum_possible_frame_gap"]],
            "possible_actual_pts_gap_seconds": [p["minimum_possible_pts_gap_seconds"], p["maximum_possible_pts_gap_seconds"]]}
            for p in pairs if p["classification"] == classification][:5]
    report = {"created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Read-only support for a later frozen candidate mechanism; no new rule or parameter evaluated",
        "scope": {"development_videos": 121, "qualified_usable_landing_events": 682,
            "protected_label_records_parsed": 0, "training_runs": 0, "model_runs": 0,
            "new_algorithm_candidates": 0, "runtime_modified": False},
        "command": {"argv": list(sys.orig_argv), "environment": {k: os.environ.get(k) for k in ("PYTHONUTF8", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE")}},
        "source_sha256": {**signatures, "code": sha(__file__), "imported_selection_helper": sha(HERE / "code/selection_audit_v001.py"),
            "existing_competition_audit": sha(audit_path), "existing_candidate_details": sha(detail_path), "real_P1_predictions": sha(pred_path)},
        "definitions": {"adjacency": "Consecutive qualified usable landing labels within a video, ordered by native source interval start/end/event_id. Does not assert completeness or temporal adjacency among all real contacts.",
            "gap": "Difference of decoded native source frame indexes; not count of frames strictly between them. No further lag correction.",
            "possible_frame_gap": "Earliest allowed right minus latest allowed left through latest allowed right minus earliest allowed left.",
            "actual_pts_gap": "Same endpoint frames mapped through the frozen original PTS list; no FPS conversion or resampling.",
            "overlap": "Any overlap of original closed source label intervals is reported separately and excluded from distinct-event gap bins, even if unknown filtering removes the shared frames.",
            "necessarily_lt10": "Maximum possible frame gap <10, conditional on both qualified label intervals describing distinct correct events.",
            "possibly_lt10": "Minimum possible gap <10 but maximum >=10; timing uncertainty prevents a definite claim.",
            "phase": "Unchanged source event phase metadata, used only to separate e.g. rally from serve; not newly inferred.",
            "boundary_shift_clue": "The blocked target is tied for nearest usable landing interval and blocker is outside all usable landing intervals and target source interval; report distances without inferring that it is the same physical event. Hit/unknown categories remain visible."},
        "adjacent_interval_summary": pairs_summary(pairs), "by_family": by_family,
        "by_source_phase_pair": by_phase, "illustrative_identifiers": bucket_examples,
        "competition_23_summary": {"missed_events": 23, "blocked_candidates": len(blockers),
            "blocker_category_counts": dict(Counter(r["blocker_category"] for r in blockers)),
            "target_boundary_relation_counts": dict(Counter(r["target_boundary_relation"] for r in blockers)),
            "boundary_distance_frames": stat([r["target_boundary_distance_frames"] for r in blockers]),
            "boundary_distance_seconds": stat([r["target_boundary_distance_seconds"] for r in blockers]),
            "unadjudicated_boundary_shift_clues": sum(r["unadjudicated_boundary_shift_clue"] for r in blockers),
            "boundary_shift_clues_by_label_category": dict(Counter(r["blocker_category"] for r in blockers if r["unadjudicated_boundary_shift_clue"])),
            "same_target_usable_interval_count_is_zero_by_miss_definition": True,
            "other_landing_pair_classifications": dict(Counter(p["classification"] for r in blockers for p in r["blocker_landing_to_target_interval_pairs"]))},
        "artifacts": [{"path": str(path.relative_to(HERE)), "bytes": path.stat().st_size, "sha256": sha(path)} for path in sorted(run.iterdir())],
        "limits": ["Existing labels are provisional and development-exposed. These interval statements do not establish exact physical truth frames.",
            "Hit-only blocker labels are not reclassified as landings. Unmarked/unknown points are not automatically false positives.",
            "The missed-target definition makes a blocker inside its usable landing interval impossible; apparent early boundary shifts require independent review.",
            "One close pair does not prescribe a replacement cooldown value. No threshold, false-positive filter, or candidate ranking was tried."]}
    save(out, report)
    save(run / "run_status.json", {"completed": True, "exit_code": 0, "mode": "read_only_existing_label_and_cache_diagnosis",
        "command": report["command"], "code_sha256": sha(__file__), "report_path": str(out), "report_sha256": sha(out)})
    print(json.dumps({"output": str(out), "adjacent_summary": report["adjacent_interval_summary"],
        "phase_summary": by_phase, "competition_summary": report["competition_23_summary"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
