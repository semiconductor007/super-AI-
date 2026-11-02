"""Attribute the fixed P1 known-event misses before choosing new algorithms."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from selection_audit_v001 import FOUNDATION, HERE, evaluator, load, sha, save


def main():
    args = SimpleNamespace(labels=HERE.parents[1] / "04_训练集事件标注_154段.json",
        input_manifest=FOUNDATION / "cache/native121/manifest.json",
        native_index=FOUNDATION / "cache/native121/native_index.json")
    allowed, protected, metadata, families, catalogs, signatures = evaluator.load_sources(args)
    audit = load(HERE / "analysis/selection_audit_v001.json")
    details = load(HERE / "runs/selection_audit_v001/qualifying_candidates.json")
    assert sha(HERE / "runs/selection_audit_v001/qualifying_candidates.json") == audit["source_hashes"]["candidate_details"]
    raw = defaultdict(list)
    for line in (FOUNDATION / "cache/server_native121_evidence_v001/S0/probe_raw_ball.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["video_id"] is None:
            continue
        assert row["video_id"] in allowed and row["video_id"] not in protected
        raw[row["video_id"]].append(row)
    index = {row["clip_id"]: row for row in load(args.native_index)["clips"]}
    rejected = {}
    for vid in sorted(allowed):
        pts = index[vid]["pts_seconds"]
        accepted = [r for r in raw[vid] if r["detection"] and r["detection"]["conf"] >= 0.75]
        per_frame, eligible = {}, []
        for j, row in enumerate(accepted):
            fid, d = row["input_frame_id"], row["detection"]
            frame = fid-1
            if j == 0 or j == len(accepted)-1:
                per_frame[frame] = {"reason": "insufficient_accepted_side_observation"}
                continue
            prev, nxt = accepted[j-1]["detection"], accepted[j+1]["detection"]
            fall, rise = d["y"]-prev["y"], d["y"]-nxt["y"]
            peak = d["y"] > prev["y"] and d["y"] >= nxt["y"]
            before = [d["y"]-accepted[k]["detection"]["y"] for k in range(max(0, j-2), j)
                      if accepted[k]["input_frame_id"] >= 1 and abs(pts[accepted[k]["input_frame_id"]-1]-pts[frame]) <= .080+1e-9]
            after = [d["y"]-accepted[k]["detection"]["y"] for k in range(j+1, min(len(accepted), j+3))
                     if accepted[k]["input_frame_id"] >= 1 and abs(pts[accepted[k]["input_frame_id"]-1]-pts[frame]) <= .080+1e-9]
            if not peak:
                reason = "not_image_y_local_maximum"
            elif fall >= 2 and rise >= 1:
                reason = "qualifying_original"
            elif not before or not after:
                reason = "fallback_missing_side_within_80ms"
            elif max(before) < 2:
                reason = "fallback_fall_below_2_native_px"
            elif max(after) < 1:
                reason = "fallback_rise_below_1_native_px"
            else:
                reason = "qualifying_fallback"
            per_frame[frame] = {"reason": reason, "fall_native_px": fall, "rise_native_px": rise,
                "fallback_before_native_px": before, "fallback_after_native_px": after,
                "previous_source_frame": accepted[j-1]["input_frame_id"]-1,
                "next_source_frame": accepted[j+1]["input_frame_id"]-1}
            if reason.startswith("qualifying_"):
                eligible.append(frame)
        assert eligible == [r["candidate_native_frame"] for r in details[vid]], (vid, "Candidate derivation disagrees with actual lifecycle")
        rejected[vid] = per_frame
    events = []
    for item in audit["unsupported_landing_events_without_qualifying_candidate"]:
        vid, eid = item["video_id"], item["event_id"]
        event = next(e for e in catalogs[vid]["usable"] if e["event_id"] == eid)
        accepted_frames = [f for f in event["frames"] if f in rejected[vid]]
        reasons = [rejected[vid][f]["reason"] for f in accepted_frames]
        # Sequential gates determine the furthest stage reached by any labeled frame.
        if not accepted_frames:
            stage = "no_confident_ball_observation_in_labeled_interval"
        elif all(r == "insufficient_accepted_side_observation" for r in reasons):
            stage = "no_two_sided_trajectory_observation"
        elif all(r in ("insufficient_accepted_side_observation", "not_image_y_local_maximum") for r in reasons):
            stage = "no_image_y_local_maximum_in_labeled_interval"
        else:
            stage = "local_maximum_fails_fixed_amplitude_or_80ms_support"
        events.append({**item, "furthest_failure_stage": stage,
            "accepted_observation_details": {str(f): rejected[vid][f] for f in accepted_frames},
            "raw_interval_confidences": [{"source_frame": f, "detector_confidence": raw[vid][f+1]["detection"]["conf"] if raw[vid][f+1]["detection"] else None}
                                          for f in event["frames"] if f+1 < len(raw[vid])]})
    groups = defaultdict(Counter)
    for row in events:
        groups[row["family"]][row["furthest_failure_stage"]] += 1
    potential = audit["unsupported_landing_events_with_qualifying_candidate"]
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": {"videos": 121, "protected_labels_parsed": 0,
        "geometry_candidates_exactly_match_real_lifecycle_audit": True, "runtime_changed": False, "candidate_parameters_changed": False},
        "hashes": {"code": sha(__file__), "competition_audit": sha(HERE / "analysis/selection_audit_v001.json"), **signatures},
        "missing_qualifying_candidate_count": len(events), "failure_stage_counts": dict(Counter(r["furthest_failure_stage"] for r in events)),
        "failure_stage_counts_by_family": dict(groups),
        "competition_landing_misses": {"count": len(potential), "candidate_branch_counts": dict(Counter(r["branch"] for e in potential for r in e["blocked_candidates"])),
            "blocker_category_counts": dict(Counter(r["blocker_category"] for e in potential for r in e["blocked_candidates"])),
            "by_native_median_fps": dict(Counter(str(round(1/e["median_frame_seconds"], 3)) for e in potential))},
        "events": events,
        "interpretation": ["Failure categories diagnose existing native interval labels, not exact ground truth pixel locations.",
            "A missing image-y local maximum may reflect projection geometry, detector errors, or label timing; this audit does not identify which.",
            "No parameter or model was changed. New candidate generation needs a separate mechanism and complete-coverage evaluation."]}
    path = HERE / "analysis/selection_audit_failure_v001.json"
    save(path, report)
    print(json.dumps({"output": str(path), "failure_stage_counts": report["failure_stage_counts"], "competition_landing_misses": report["competition_landing_misses"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
