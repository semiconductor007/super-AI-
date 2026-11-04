"""Compact whole-subsystem results and locate current losses without new fitting."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUN = EXP / "runs/lofo_v001"
DATA = EXP / "runs/dataset_v002"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    report = read(RUN / "report.json")
    index = [json.loads(s) for s in (DATA / "index.jsonl").read_text(encoding="utf-8").splitlines()]
    scores = np.load(RUN / "oof_probabilities.npy", allow_pickle=False)
    timeline = read(ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json")
    events = {e["event_id"]: {**e, "video_id": c["clip_id"], "camera_family": c["camera_family"]}
              for c in timeline["clips"] for e in c["events"]}
    allowed = set(read(ROOT / "experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
    assert {c["clip_id"] for c in timeline["clips"]} == allowed
    changes = read(RUN / "evaluation/matched_event_changes.json")["full_pool"]
    by_video = defaultdict(list)
    for row in index:
        by_video[row["video_id"]].append(row)
    lost = []
    for eid in changes["lost_event_ids"]:
        e = events[eid]
        a, b = e["frame_interval"]
        rows = [r for r in by_video[e["video_id"]] if a <= r["native_frame"] <= b]
        if not rows:
            reason, best = "no_candidate", None
        else:
            scored = [(float(scores[r["row_index"], 0] - scores[r["row_index"], 1:].max()), r) for r in rows]
            margin, best_row = max(scored, key=lambda x: x[0])
            p = scores[best_row["row_index"]]
            reason = "final_time_competition" if margin > 0 else ("classified_background" if p[2] >= p[1] else "classified_racket")
            best = dict(candidate_id=best_row["candidate_id"], probabilities=p.tolist())
        lost.append(dict(event_id=eid, video_id=e["video_id"], camera_family=e["camera_family"], reason=reason, best_candidate=best))
    families = {}
    current = report["evaluation"]["arms"]["full_pool"]["strict"]
    previous = report["evaluation"]["arms"]["previous_trajectory_joint"]["strict"]
    base = {r["camera_family"]: r for r in previous["families"]}
    for f in current["families"]:
        b = base[f["camera_family"]]
        families[f["camera_family"]] = dict(previous=b, current=f, f1_difference=f["f1"]-b["f1"],
                                             lost_reasons=dict(Counter(r["reason"] for r in lost if r["camera_family"] == f["camera_family"])))
    selected = read(RUN / "evaluation/full_pool/predictions.json")
    source_counts = Counter("+".join(sorted(r["sources"])) for r in selected)
    result = dict(run_status=read(RUN / "run_status.json"), dataset_counts=read(DATA / "manifest.json")["counts"],
                  dataset_manifest_sha256=report["dataset_manifest_sha256"], protocol_sha256=report["protocol_sha256"],
                  evaluation=report["evaluation"], fits=report["fits"],
                  source_changes=families, selected_candidate_sources=dict(source_counts),
                  lost_event_reason_counts=dict(Counter(r["reason"] for r in lost)),
                  changed_event_identity_limitation="Counts follow the frozen maximum matching; losses are not all caused by the same prediction move",
                  classification_limit="Reason describes the final model score/selection state, not a proven causal diagnosis of the learned model",
                  full_pipeline_fps=None, protected33_used=False, public15_used=False)
    (EXP / "analysis/comparison.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (RUN / "evaluation/lost_event_decisions.json").write_text(json.dumps(lost, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(lost=result["lost_event_reason_counts"], selected_sources=dict(source_counts)), ensure_ascii=False))


if __name__ == "__main__":
    main()
