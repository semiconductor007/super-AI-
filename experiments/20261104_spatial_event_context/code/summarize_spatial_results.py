"""Summarize completed spatial-event OOF evidence without new fitting/scoring."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/lofo_v001"
DATA = EXP / "runs/dataset_v001"
OLD = ROOT / "experiments/20261104_event_decision_rebuild"
TIMELINE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding="utf-8").splitlines() if s.strip()]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric_row(arm):
    return {**arm["metrics"], "source_macro_f1": arm["source_macro_f1"],
            "total_predictions": arm["total_predictions"], "excluded": arm["excluded"]}


def main():
    report = read(RUN / "report.json")
    old_report = read(OLD / "runs/lofo_v001/report.json")
    server = read(EXP / "analysis/server_execution_v001.json")
    run_status = read(RUN / "run_status.json")
    assert run_status["completed"] and run_status["exit_code"] == 0 and report["training_fits"] == 10
    arms = {name: value["strict"] for name, value in report["evaluation"]["arms"].items()}
    previous, current = arms["previous_event"], arms["full_spatial"]
    trajectory = old_report["evaluation"]["arms"]["previous_trajectory_joint"]["strict"]
    by_family = {name: {r["camera_family"]: r for r in doc["families"]}
                 for name, doc in (("previous", previous), ("current", current), ("trajectory", trajectory))}
    spatial_coverage = {row["family"]: row for row in server["families"]}
    timeline = read(TIMELINE)
    allowed = set(read(ROOT / "experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
    assert {c["clip_id"] for c in timeline["clips"]} == allowed
    events = {e["event_id"]: {**e, "video_id": c["clip_id"], "camera_family": c["camera_family"]}
              for c in timeline["clips"] for e in c["events"]}
    changes = read(RUN / "evaluation/matched_event_changes.json")["full_spatial"]
    index = lines(DATA / "index.jsonl")
    scores = np.load(RUN / "oof_probabilities.npy", allow_pickle=False)
    assert {r["video_id"] for r in index} <= allowed and len(index) == len(scores)
    by_video = defaultdict(list)
    for row in index:
        by_video[row["video_id"]].append(row)
    predictions = read(RUN / "evaluation/full_spatial/predictions.json")
    selected = {p["candidate_id"] for p in predictions}
    lost = []
    for eid in changes["lost_event_ids"]:
        event = events[eid]
        lo, hi = event["frame_interval"]
        rows = [r for r in by_video[event["video_id"]] if lo <= r["native_frame"] <= hi]
        best, positive, selected_inside = None, [], []
        if not rows:
            reason = "no_candidate"
        else:
            ranked = [(float(scores[r["row_index"], 0] - max(scores[r["row_index"], 1:])), r) for r in rows]
            margin, row = max(ranked, key=lambda item: item[0])
            p = scores[row["row_index"]]
            positive = [r["candidate_id"] for d, r in ranked if d > 0]
            selected_inside = [r["candidate_id"] for r in rows if r["candidate_id"] in selected]
            if positive:
                reason = "matching_assignment_with_selected_candidate" if selected_inside else "final_time_competition"
            else:
                reason = "classified_background" if p[2] >= p[1] else "classified_racket"
            best = dict(candidate_id=row["candidate_id"], probabilities=p.tolist(), margin=margin)
        lost.append(dict(event_id=eid, video_id=event["video_id"], camera_family=event["camera_family"],
            reason=reason, interval_candidates=len(rows), eligible_candidate_ids=positive,
            selected_interval_candidate_ids=selected_inside, best_candidate=best))
    old_lost = read(OLD / "runs/lofo_v001/evaluation/lost_event_decisions.json")
    old90 = {r["event_id"] for r in old_lost}
    assert len(old90) == 90
    strict = read(RUN / "evaluation/full_spatial/strict.json")
    still_missed = set(strict["missed_event_ids"])
    repaired90 = old90 - still_missed
    old90_by_reason = {reason: dict(previous_lost=sum(r["reason"] == reason for r in old_lost),
        recovered_now=sum(r["reason"] == reason and r["event_id"] in repaired90 for r in old_lost))
        for reason in sorted({r["reason"] for r in old_lost})}
    families = []
    for family, c in by_family["current"].items():
        b, t = by_family["previous"][family], by_family["trajectory"][family]
        families.append(dict(camera_family=family, videos=len(c["clips"]),
            previous={k: b[k] for k in ("tp", "fp", "fn", "f1")},
            current={k: c[k] for k in ("tp", "fp", "fn", "f1")},
            trajectory={k: t[k] for k in ("tp", "fp", "fn", "f1")},
            delta_tp=c["tp"]-b["tp"], delta_fp=c["fp"]-b["fp"],
            delta_f1_pp=100*(c["f1"]-b["f1"]),
            previous_delta_vs_trajectory_pp=100*(b["f1"]-t["f1"]),
            current_delta_vs_trajectory_pp=100*(c["f1"]-t["f1"]),
            previously_declined=b["f1"] < t["f1"],
            recovered_events=sum(events[e]["camera_family"] == family for e in changes["recovered_event_ids"]),
            lost_events=sum(r["camera_family"] == family for r in lost),
            lost_reasons=dict(Counter(r["reason"] for r in lost if r["camera_family"] == family)),
            repaired_prior90=sum(events[e]["camera_family"] == family for e in repaired90),
            spatial_evidence=spatial_coverage[family]))
    restricted = read(RUN / "evaluation/previous_positions_only/predictions.json")
    restricted_ids = {p["candidate_id"] for p in restricted}
    full_ids = {p["candidate_id"] for p in predictions}
    restricted_strict = read(RUN / "evaluation/previous_positions_only/strict.json")
    full_matched = {p["event_id"] for p in strict["matching"]["pairs"]}
    restricted_matched = {p["event_id"] for p in restricted_strict["matching"]["pairs"]}
    evidence = [RUN / "report.json", DATA / "manifest.json", RUN / "oof_probabilities.npy",
                EXP / "analysis/server_execution_v001.json", OLD / "runs/lofo_v001/report.json",
                OLD / "runs/lofo_v001/evaluation/lost_event_decisions.json", TIMELINE]
    result = dict(schema="spatial_event_comparison.v1", summarized_utc=datetime.now(timezone.utc).isoformat(),
        current=metric_row(current), previous_event=metric_row(previous), parent=metric_row(arms["parent"]),
        trajectory_reference=metric_row(trajectory), previous_positions_only=metric_row(arms["previous_positions_only"]),
        delta=dict(tp=current["metrics"]["tp"]-previous["metrics"]["tp"],
            fp=current["metrics"]["fp"]-previous["metrics"]["fp"],
            f1_pp=100*(current["metrics"]["f1"]-previous["metrics"]["f1"]),
            source_macro_f1_pp=100*(current["source_macro_f1"]-previous["source_macro_f1"]),
            source_up=sum(r["delta_f1_pp"] > 0 for r in families),
            source_down=sum(r["delta_f1_pp"] < 0 for r in families)),
        matched_event_changes={k: len(v) for k, v in changes.items()},
        lost_event_reasons=dict(Counter(r["reason"] for r in lost)),
        prior90=dict(total=90, recovered=len(repaired90), still_missed=len(old90 & still_missed),
            by_previous_reason=old90_by_reason, recovered_event_ids=sorted(repaired90)),
        source_changes=families,
        previously_declining_six=[{k: r[k] for k in ("camera_family", "delta_tp", "delta_fp", "delta_f1_pp",
            "current_delta_vs_trajectory_pp", "repaired_prior90")} for r in families if r["previously_declined"]],
        added_position_diagnostic=dict(newly_selected=sorted(full_ids-restricted_ids),
            displaced_selected=sorted(restricted_ids-full_ids),
            newly_matched_events=sorted(full_matched-restricted_matched),
            displaced_matched_events=sorted(restricted_matched-full_matched),
            new_selected_rows=[p for p in predictions if p["candidate_id"] not in restricted_ids],
            meaning="Same trained model/probabilities; no separately trained no-3D ablation. Expanded training pool can still alter learning."),
        dataset_counts=read(DATA / "manifest.json")["counts"],
        training=dict(fits=report["training_fits"], epochs_per_fit=80, run_wall_seconds=run_status["wall_seconds"],
            fit_seconds=sum(r["fit_seconds"] for r in report["fits"])),
        evidence_collection=dict(counts=server["counts"], outer_wall_seconds=server["outer_wall_seconds"],
            runner_wall_seconds=server["runner_wall_seconds"], timing_scope=server["semantics"]),
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in evidence},
        limitations=["Final model state explains a lost event, not proven feature/loss causation.",
            "Spatial evidence, source flags and expanded-pool retraining changed together; this run does not isolate their causal contributions.",
            "Some families improve despite no table/3D evidence at inference; cannot attribute all gains directly to 3D.",
            "Provisional source-declared121 development OOF; not official coordinate score or independent blind test.",
            "Evidence-only GPU cost plus cached event runtime is not complete competition inference FPS."],
        new_fits=0, new_score_runs=0, protected33_used=False, public15_used=False)
    save(RUN / "evaluation/lost_event_decisions.json", lost)
    save(EXP / "analysis/comparison_v001.json", result)
    print(json.dumps(dict(delta=result["delta"], changes=result["matched_event_changes"],
        lost_reasons=result["lost_event_reasons"], prior90=result["prior90"]["by_previous_reason"],
        prior90_recovered=len(repaired90), prior90_still_missed=len(old90 & still_missed),
        new_selected=result["added_position_diagnostic"]["newly_selected"],
        previously_declining_six=result["previously_declining_six"]), ensure_ascii=False))


if __name__ == "__main__":
    main()
