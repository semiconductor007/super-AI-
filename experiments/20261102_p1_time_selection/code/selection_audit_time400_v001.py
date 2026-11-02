"""One predeclared 400ms cached event-selection counterfactual; no tuning."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from types import SimpleNamespace
from selection_audit_v001 import FOUNDATION, HERE, evaluator, load, sha, save, category


def event_states(events, frames):
    matching = evaluator.maximum_matching(events, frames)
    supported = set(matching["individually_supported_ids"])
    return {e["event_id"]: {
        "interval_supported": e["event_id"] in supported,
        "matched_in_every_maximum_matching": (e["event_id"] in supported and
            evaluator.maximum_matching([v for v in events if v["event_id"] != e["event_id"]], frames)["covered"] < matching["covered"])
    } for e in events}


def main():
    plan_path = HERE / "analysis/selection_time400_plan_v001.json"
    plan = load(plan_path)
    assert plan["candidate"]["minimum_source_pts_gap_seconds"] == .4
    assert plan["candidate"]["comparison_epsilon_seconds"] == 1e-9
    run_dir = HERE / "runs/selection_audit_time400_v001"
    output = HERE / "analysis/selection_time400_v001.json"
    if output.exists() or run_dir.exists():
        raise FileExistsError("Do not overwrite candidate results")
    args = SimpleNamespace(labels=HERE.parents[1] / "04_训练集事件标注_154段.json",
        input_manifest=FOUNDATION / "cache/native121/manifest.json",
        native_index=FOUNDATION / "cache/native121/native_index.json")
    allowed, protected, metadata, families, catalogs, signatures = evaluator.load_sources(args)
    audit_path = HERE / "analysis/selection_audit_v001.json"
    audit = load(audit_path)
    detail_path = HERE / "runs/selection_audit_v001/qualifying_candidates.json"
    assert sha(detail_path) == audit["source_hashes"]["candidate_details"]
    details = load(detail_path)
    native = {r["clip_id"]: r for r in load(args.native_index)["clips"]}
    evidence = FOUNDATION / "cache/server_native121_evidence_v001"
    raw_path = evidence / "S0/probe_raw_ball.jsonl"
    assert sha(raw_path) == audit["source_hashes"]["raw_ball"]
    raw, actual = defaultdict(list), defaultdict(list)
    for line in raw_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["video_id"] is None:
            continue
        assert row["video_id"] in allowed and row["video_id"] not in protected
        raw[row["video_id"]].append(row)
    for line in (evidence / "S1/predictions.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["video_id"] in allowed
        actual[row["video_id"]].append({k: row[k] for k in ("frame_id", "x", "y")})
    frames = {"P1_10_frames": {}, "P1_400ms": {}}
    changed, gained, lost, fps_groups = [], [], [], {}
    output_predictions = []
    for vid in sorted(allowed):
        candidates = details[vid]
        assert [r["candidate_input_frame"] for r in candidates] == sorted(r["candidate_input_frame"] for r in candidates)
        assert [r["at_input_frame"] for r in candidates] == sorted(r["at_input_frame"] for r in candidates)
        pts = native[vid]["pts_seconds"]
        baseline, candidate = [], []
        last_fid, last_pts = -10_000, None
        for row in candidates:
            fid, frame = row["candidate_input_frame"], row["candidate_native_frame"]
            assert frame == fid-1
            time = pts[frame]
            assert time == row["candidate_native_pts"]
            ball = raw[vid][fid]["detection"]
            prediction = {"frame_id": frame, "x": ball["x"], "y": ball["y"]}
            if fid-last_fid >= 10:
                baseline.append(prediction)
                last_fid = fid
            if last_pts is None or time-last_pts >= .4-1e-9:
                candidate.append(prediction)
                last_pts = time
        assert baseline == actual[vid], (vid, "Chronological 10-frame selection not exact")
        a, b = [r["frame_id"] for r in baseline], [r["frame_id"] for r in candidate]
        frames["P1_10_frames"][vid], frames["P1_400ms"][vid] = a, b
        output_predictions.extend({"video_id": vid, **r} for r in candidate)
        for kind, values in (("added", sorted(set(b)-set(a))), ("removed", sorted(set(a)-set(b)))):
            changed.extend({"video_id": vid, "family": families[vid], "kind": kind,
                            "frame_id": frame, "category": category(catalogs[vid], frame)} for frame in values)
        events = [e for e in catalogs[vid]["usable"] if e["kind"] == "landing"]
        old, new = event_states(events, a), event_states(events, b)
        for event in events:
            eid = event["event_id"]
            if old[eid]["interval_supported"] == new[eid]["interval_supported"]:
                continue
            target = gained if new[eid]["interval_supported"] else lost
            target.append({"video_id": vid, "family": families[vid], "event_id": eid,
                "interval": event["native_interval"], "baseline": old[eid], "candidate": new[eid],
                "baseline_support_frames": sorted(set(event["frames"]) & set(a)),
                "candidate_support_frames": sorted(set(event["frames"]) & set(b))})
        fps_groups[vid] = "fps_" + str(round(audit["videos"][vid]["native_median_fps"], 3))
    evaluated = evaluator.evaluate(frames, catalogs, families)
    by_fps = evaluator.evaluate(frames, catalogs, fps_groups)
    losses = [r for r in evaluated["source_group_changes"] if r["covered_change"] < 0]
    delta = evaluated["arms"]["P1_400ms"]["totals"]["primary"]["covered_landings"] - evaluated["arms"]["P1_10_frames"]["totals"]["primary"]["covered_landings"]
    save(run_dir / "coverage.json", evaluated)
    save(run_dir / "coverage_by_native_fps.json", by_fps)
    save(run_dir / "event_and_prediction_changes.json", {"output_frame_changes": changed, "interval_support_gains": gained, "interval_support_losses": lost})
    predictions_path = run_dir / "predictions.jsonl"
    with predictions_path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in output_predictions:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "scope": {
        "mode": "cached_exact_candidate_selection_counterfactual", "videos": 121, "raw_input_frames": 19778,
        "full_P1_baseline_lifecycle_exactly_replayed_in_prior_audit": True,
        "chronological_10_frame_selection_exact_to_real_baseline_frame_and_xy": True,
        "real_model_calls": 0, "protected_label_records_parsed": 0, "runtime_changed": False,
        "candidate_thresholds_evaluated": [0.4], "official_batch_or_full_inference_FPS_claimed": False},
        "hashes": {"plan": sha(plan_path), "code": sha(__file__), "source_competition_audit": sha(audit_path),
            "candidate_details": sha(detail_path), "raw_ball_stream": sha(raw_path), **signatures,
            "outputs": {p.name: sha(p) for p in sorted(run_dir.iterdir())}},
        "totals": {name: arm["totals"] for name, arm in evaluated["arms"].items()},
        "source_group_changes": evaluated["source_group_changes"],
        "native_fps_group_changes": by_fps["source_group_changes"],
        "prediction_lines": {"baseline": sum(len(v) for v in frames["P1_10_frames"].values()), "candidate": len(output_predictions)},
        "frame_changes": {kind: {"count": sum(r["kind"] == kind for r in changed),
            "categories": dict(Counter(r["category"] for r in changed if r["kind"] == kind))} for kind in ("added", "removed")},
        "known_landing_interval_support_changes": {"gained": len(gained), "lost": len(lost),
            "gained_mandatory_in_candidate": sum(r["candidate"]["matched_in_every_maximum_matching"] for r in gained),
            "lost_mandatory_in_baseline": sum(r["baseline"]["matched_in_every_maximum_matching"] for r in lost)},
        "decision": "reject_simple_400ms_conversion" if delta < 0 or losses else "do_not_adopt_on_partial_labels_alone",
        "known_landing_coverage_delta": delta, "source_groups_with_coverage_loss": [r["family"] for r in losses],
        "limits": ["This is one predeclared hypothesis, not a threshold search and not a hidden-FPS robustness fix.",
            "400ms is a historical 25fps equivalent reference; no claim establishes it as a universal bounce separation.",
            "Known-event coverage is not full-video F1 or independent generalization; hit-only output categories remain confusion candidates.",
            "Candidate output uses real cached detector XY, but no candidate runtime or fresh video/model inference occurred.",
            "Matching counts and interval support changes are separate; event identities may be ambiguous for overlapping label intervals."]}
    save(output, report)
    save(run_dir / "run_status.json", {"completed": True, "exit_code": 0, "mode": "cached_exact_candidate_selection_counterfactual",
        "is_official_real_inference_batch": False, "real_model_calls": 0, "threshold_evaluations": 1,
        "output_report": str(output), "output_report_sha256": sha(output)})
    print(json.dumps({"output": str(output), "decision": report["decision"], "coverage_delta": delta,
        "totals": report["totals"], "frame_changes": report["frame_changes"],
        "support_changes": report["known_landing_interval_support_changes"], "group_changes": report["source_group_changes"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
