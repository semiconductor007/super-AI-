"""Compare one completed event-set arm with frozen 2D results; never rescore."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/lofo_v001"
BASE = ROOT / "experiments/20261105_coverage_aware_events/runs/lofo_v001/evaluation/window_dense_union/strict.json"
TIMELINE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json"
ALLOWED = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(row):
    return row["clip_id"], row["native_frame_id"]


def point(row):
    return {k: row[k] for k in ("clip_id", "native_frame_id", "pts_seconds",
                               "candidate_id", "assessment")}


def inside(time, event, tolerance=0.):
    a, b = event["pts_interval_seconds"]
    return a-tolerance-1e-9 <= time <= b+tolerance+1e-9


def main():
    inputs = dict(baseline=BASE, current=RUN / "evaluation/strict.json",
                  inventory=EXP / "analysis/error_inventory_v001.json",
                  timeline=TIMELINE, allowed=ALLOWED, status=RUN / "run_status.json",
                  report=RUN / "report.json", protocol=EXP / "protocol_v001.json")
    if not inputs["current"].exists():
        raise SystemExit("Results are not ready; this script does not wait or launch work.")
    status = read(inputs["status"])
    if not status["completed"] or status["exit_code"] != 0:
        raise SystemExit("Wait until the fixed training/evaluation run completes successfully.")
    report = read(inputs["report"])
    assert report["training_fits"] == 10
    assert len(report["fits"]) == 10 and all(f["epochs"] == 80 for f in report["fits"])
    old, new, inventory = (read(inputs[name]) for name in ("baseline", "current", "inventory"))
    assert sha(BASE) == inventory["input_sha256"][BASE.relative_to(ROOT).as_posix()]
    allowed = set(read(ALLOWED)["video_ids"])
    clips = {c["clip_id"]: c for c in read(TIMELINE)["clips"]}
    assert len(allowed) == 121 and set(clips) == allowed
    assert sha(TIMELINE) == report["timeline_sha256"]
    assert old["tolerance_seconds"] == new["tolerance_seconds"] == 0.
    assert old["eligible_positive_events"] == new["eligible_positive_events"] == 680
    assert all(p["clip_id"] in allowed for r in (old, new) for p in r["event_outcomes"])
    before = {key(p): p for p in old["event_outcomes"]}
    after = {key(p): p for p in new["event_outcomes"]}
    assert len(before) == len(old["event_outcomes"]) == 763
    assert len(after) == len(new["event_outcomes"])
    old_hit = {p["event_id"] for p in old["matching"]["pairs"]}
    new_hit = {p["event_id"] for p in new["matching"]["pairs"]}
    recovered, lost = new_hit-old_hit, old_hit-new_hit
    old_fp = {k for k, p in before.items() if p["assessment"] == "fp_in_evaluable_range"}
    new_fp = {k for k, p in after.items() if p["assessment"] == "fp_in_evaluable_range"}
    assert len(old_fp) == 136 and len(old["missed_event_ids"]) == 100
    fp_inventory = {(p["video_id"], p["frame_id"]): p for p in inventory["fp_details"]}
    assert set(fp_inventory) == old_fp

    fp_changes = []
    for k, row in sorted(fp_inventory.items()):
        now = after.get(k)
        fp_changes.append(dict(row, current_assessment=now["assessment"] if now else "absent_exact_frame"))
    by_category = {}
    for category in sorted({p["category"] for p in fp_changes}):
        subset = [p for p in fp_changes if p["category"] == category]
        by_category[category] = dict(original=len(subset),
            outcomes=dict(Counter(p["current_assessment"] for p in subset)))

    # Classify only already-scored FP by frozen label-time relations.
    eligible = set(new["matching"]["adjacency"])
    assert eligible == set(old["matching"]["adjacency"])
    current_fp_details = []
    for k in sorted(new_fp):
        p = after[k]
        events = clips[p["clip_id"]]["events"]
        same = [e["event_id"] for e in events if e["event_id"] in eligible and inside(p["pts_seconds"], e)]
        racket = [e["event_id"] for e in events if e["kind"] == "racket_hit" and inside(p["pts_seconds"], e)]
        near = [e["event_id"] for e in events if e["event_id"] in eligible
                and not inside(p["pts_seconds"], e) and inside(p["pts_seconds"], e, .04)]
        category = ("duplicate_in_eligible_table_interval" if same else
                    "inside_labeled_racket_interval" if racket else
                    "outside_table_interval_within_existing_40ms_tolerance" if near else
                    "other_evaluable_background")
        origin = ("retained_original_FP" if k in old_fp else
                  "old_output_with_changed_matching_assessment" if k in before else "new_frame_output")
        current_fp_details.append(dict(**point(p), category=category, origin=origin,
                                       table_interval_ids=same, racket_interval_ids=racket, near_table_ids=near))
    old_racket_ids = {e for p in inventory["fp_details"] for e in p["racket_interval_ids"]}
    current_racket_ids = {e for p in current_fp_details for e in p["racket_interval_ids"]}
    near_ids = {e for p in inventory["fp_details"] for e in p["near_table_ids"]}

    fn_changes = [dict(p, recovered=p["event_id"] in recovered) for p in inventory["fn_details"]]
    assert {p["event_id"] for p in fn_changes} == set(old["missed_event_ids"])
    fn_by_stage = {stage: dict(original=sum(p["stage"] == stage for p in fn_changes),
        recovered_event_ids=[p["event_id"] for p in fn_changes if p["stage"] == stage and p["recovered"]])
        for stage in sorted({p["stage"] for p in fn_changes})}
    blocked = {p["event_id"] for p in inventory["existing_current_FP_blocking_table_nominations"]}

    old_sources = {f["camera_family"]: f for f in old["per_camera_family"]}
    sources = [dict(camera_family=f["camera_family"], before=old_sources[f["camera_family"]], after=f,
        delta={m: f[m]-old_sources[f["camera_family"]][m] for m in ("tp", "fp", "fn", "f1")})
        for f in new["per_camera_family"]]
    delta = {m: new["metrics_on_evaluable_regions"][m]-old["metrics_on_evaluable_regions"][m]
             for m in ("tp", "fp", "fn", "f1")}
    assert delta["tp"] == len(recovered)-len(lost)
    assert delta["fp"] == len(new_fp-old_fp)-len(old_fp-new_fp)
    result = dict(schema="event_set_outcome_review.v1", generated_utc=datetime.now(timezone.utc).isoformat(),
        baseline_metrics=old["metrics_on_evaluable_regions"], current_metrics=new["metrics_on_evaluable_regions"],
        aggregate_delta=delta, recovered_event_ids=sorted(recovered), lost_event_ids=sorted(lost),
        original_FP=dict(total=136, absent_exact_frame=len(old_fp-set(after)),
            retained_as_FP=len(old_fp & new_fp), retained_changed_assessment=len((old_fp & set(after))-new_fp),
            categories=by_category, details=fp_changes),
        current_FP=dict(total=len(new_fp), categories=dict(Counter(p["category"] for p in current_fp_details)),
            origins=dict(Counter(p["origin"] for p in current_fp_details)), details=current_fp_details),
        original_racket_intervals=dict(total=len(old_racket_ids),
            still_containing_FP_ids=sorted(old_racket_ids & current_racket_ids),
            no_longer_containing_FP_ids=sorted(old_racket_ids-current_racket_ids)),
        original_near_table_intervals=dict(event_ids=sorted(near_ids), recovered_ids=sorted(near_ids & recovered),
                                           lost_ids=sorted(near_ids & lost)),
        original_100_FN=dict(by_stage=fn_by_stage, details=fn_changes,
            old_FP_blocked_events=len(blocked), recovered_old_FP_blocked_ids=sorted(blocked & recovered)),
        output_changes=dict(before=len(before), after=len(after), removed=len(set(before)-set(after)),
            added=len(set(after)-set(before)),
            removed_assessments=dict(Counter(before[k]["assessment"] for k in set(before)-set(after))),
            added_assessments=dict(Counter(after[k]["assessment"] for k in set(after)-set(before)))),
        source_changes=sources,
        source_macro_f1_delta=sum(s["delta"]["f1"] for s in sources)/len(sources),
        input_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in inputs.values()}, source_sha256=sha(Path(__file__)),
        interpretation=["Matching assignments are reused unchanged; no model, threshold, candidate or scoring rerun.",
            "Absence at an old frame does not establish removal of the same physical false event; label-interval persistence is separately listed for racket overlaps.",
            "FP categories describe label-time relations, not verified visual causes. Near uses the existing 40ms diagnostic convention.",
            "These repeatedly consulted source-held-out development results are not independent test evidence; no coordinate or full-video-speed conclusion."],
        operations=dict(scoring_runs=0, training_runs=0, model_forwards=0, protected33_used=False, public15_used=False, ssh=False))
    output = EXP / "analysis/outcome_review_v001.json"
    with output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(metrics=result["current_metrics"], delta=delta,
        recovered=len(recovered), lost=len(lost), old_FP_absent=result["original_FP"]["absent_exact_frame"],
        current_FP_categories=result["current_FP"]["categories"], old_FN_stages=fn_by_stage), ensure_ascii=False))


if __name__ == "__main__":
    main()
