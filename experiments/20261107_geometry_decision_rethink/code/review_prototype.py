"""Explain the completed prototype without fitting, retuning or rescoring."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
read=lambda p: json.loads(p.read_text(encoding="utf-8"))
prior=ROOT/"experiments/20261106_streaming_3d_restore/runs/cached_fusion_v002/strict.json"
run=EXP/"runs/geometry_prototype_v002"
inventory=EXP/"runs/geometry_inventory_v001/all_inferred_windows.jsonl"
summary=read(run/"report.json")
old=read(prior);new=read(run/"strict.json")
rows=[json.loads(line) for line in inventory.read_text(encoding="utf-8").splitlines()]
allowed=set(read(ROOT/"experiments/20261102_research_foundation/data/development_videos.json")["video_ids"])
assert all(r["video_id"] in allowed for r in rows)
scores=np.load(run/"oof_geometry_probabilities.npy",allow_pickle=False)
indexed={(r["video_id"],r["native_frame_id"]):(r,p) for r,p in zip(rows,scores)}
outcomes={r["prediction_id"]:r for r in old["event_outcomes"]}
pairs={r["event_id"]:outcomes[r["prediction_id"]] for r in old["matching"]["pairs"]}
lost=[]
for event in summary["old18_recovered_lost"]:
    old_prediction=pairs[event]
    row,p=indexed[old_prediction["clip_id"],old_prediction["native_frame_id"]]
    lost.append(dict(event_id=event,video_id=row["video_id"],frame_id=row["native_frame_id"],
        geometry_probabilities=p.tolist(),geometry_winner=["table","hit","background"][int(np.argmax(p))],
        original_training_annotation=row["annotation"],
        direct_previous_frame_rejected=bool(p[0]<=max(p[1:]))))
def key(r):return r["clip_id"],r["native_frame_id"]
before={key(r):r for r in old["event_outcomes"]};after={key(r):r for r in new["event_outcomes"]}
added=[after[k] for k in sorted(after.keys()-before.keys())]
removed=[before[k] for k in sorted(before.keys()-after.keys())]
report=dict(completed=True,old18_lost=lost,
    old18_lost_previous_frame_winners=dict(Counter(r["geometry_winner"] for r in lost)),
    added_output_frames_vs_old3d=len(added),removed_output_frames_vs_old3d=len(removed),
    added_assessments=dict(Counter(r["assessment"] for r in added)),
    removed_assessments=dict(Counter(r["assessment"] for r in removed)),
    training_runs=0,scoring_runs=0,new_model_forwards=0,protected33_used=False,
    limitations=["Classification at the previously matched frame; not visual cause attribution",
                 "Incomplete/excluded supervision remains excluded; this report does not relabel events"],
    input_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
        for p in (prior,run/"strict.json",run/"report.json",inventory,run/"oof_geometry_probabilities.npy",Path(__file__))})
target=EXP/"analysis/prototype_review_v001.json"
with target.open("x",encoding="utf-8") as f:json.dump(report,f,ensure_ascii=False,indent=2)
print(json.dumps(report,ensure_ascii=False))
