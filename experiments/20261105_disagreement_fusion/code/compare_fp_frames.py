"""Compare saved strict frame identities; no model forward or scoring."""
import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare():
    evaluation = EXP / "runs/fusion_lofo_v001/evaluation"
    paths = {arm: evaluation / arm / "strict.json" for arm in
             ("residual_fusion", "union", "previous_complete_2d", "window")}
    results = {arm: read(path) for arm, path in paths.items()}
    key = lambda event: (event["clip_id"], event["native_frame_id"])
    maps = {arm: {key(event): event for event in result["event_outcomes"]}
            for arm, result in results.items()}
    assert all(len(maps[arm]) == len(result["event_outcomes"])
               for arm, result in results.items())
    sets = {arm: set(events) for arm, events in maps.items()}
    index_path = ROOT / "experiments/20261104_event_decision_rebuild/runs/dataset_v002/index.jsonl"
    index = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
    rows = {(row["video_id"], row["native_frame"]): row for row in index}
    zero_path = EXP / "analysis/zero_residual_v001.json"
    zero = read(zero_path)
    feature_path = ROOT / zero["features_npz"]["path"]
    assert sha(feature_path) == zero["features_npz"]["sha256"]
    features = np.load(feature_path, allow_pickle=False)["features"]
    checks = {}
    for flag, arm in (("old_selected", "previous_complete_2d"),
                      ("window_selected", "window"), ("union_selected", "union")):
        column = zero["feature_names"].index(flag)
        selected = {frame for frame, row in rows.items()
                    if bool(features[row["row_index"], column])}
        assert selected == sets[arm]
        checks[flag] = dict(column=column, selected_frames=len(selected),
                            matches_saved_control_frames=True)

    def category(frame):
        old, window = frame in sets["previous_complete_2d"], frame in sets["window"]
        return "both" if old and window else "old_only" if old else "window_only" if window else "neither"

    def categories(frames):
        counts = Counter(category(frame) for frame in frames)
        return {name: counts[name] for name in ("neither", "old_only", "window_only", "both")}

    def statuses(frames, outcomes):
        return dict(sorted(Counter(outcomes[frame]["assessment"] for frame in frames).items()))

    old, new = sets["union"], sets["residual_fusion"]
    old_map, new_map = maps["union"], maps["residual_fusion"]
    old_fp = {frame for frame in old if old_map[frame]["assessment"] == "fp_in_evaluable_range"}
    new_fp = {frame for frame in new if new_map[frame]["assessment"] == "fp_in_evaluable_range"}
    common, introduced, removed = old & new, new - old, old - new
    added_fp, removed_fp = new_fp - old_fp, old_fp - new_fp
    transitions = Counter(old_map[frame]["assessment"] + " -> " + new_map[frame]["assessment"]
                          for frame in common)
    families = []
    for family in results["residual_fusion"]["per_camera_family"]:
        members = {frame for frame, row in rows.items() if row["camera_family"] == family["camera_family"]}
        families.append(dict(camera_family=family["camera_family"],
            union_fp=len(old_fp & members), residual_fp=len(new_fp & members),
            fp_net=len(new_fp & members) - len(old_fp & members),
            added_fp_frames=len(added_fp & members), removed_fp_frames=len(removed_fp & members),
            added_fp_categories=categories(added_fp & members),
            new_output_fp=len(new_fp & introduced & members),
            removed_output_fp=len(old_fp & removed & members),
            retained_frames_into_fp=len((new_fp & common & members) - old_fp),
            retained_frames_out_of_fp=len((old_fp & common & members) - new_fp),
            union_output_frames=len(old & members), union_output_frames_retained=len(common & members),
            new_output_frames=len(introduced & members), removed_output_frames=len(removed & members)))
    old_matches = {pair["event_id"] for pair in results["union"]["matching"]["pairs"]}
    new_matches = {pair["event_id"] for pair in results["residual_fusion"]["matching"]["pairs"]}
    sources = list(paths.values()) + [index_path, zero_path, feature_path, Path(__file__).resolve(),
        EXP / "versions/v001/participant/pingpang/participant/event_disagreement_v001/features.py"]
    return dict(created_utc=datetime.now(timezone.utc).isoformat(),
        scope="Saved 121-source-LOFO strict outcomes and zero-residual features only; no model forward, scoring or threshold search",
        definitions=dict(frame_identity=["clip_id", "native_frame_id"],
            added_fp_frames="Residual FP frame keys absent from the original union FP frame set",
            removed_fp_frames="Original union FP frame keys absent from the residual FP frame set",
            expert_category="Original expert final selected native frame, not a claim that its probability or nearby window rejected the event",
            boundary="A newly output FP frame is not necessarily a new physical false event; disappearance of an FP frame is not proof the physical error disappeared. Existing one-to-one matching may change the assessment of a retained frame.",
            matching="Uses saved matching only, with no reassessment or rematching"),
        feature_flag_checks=checks,
        all_frames=dict(union=len(old), residual=len(new), common=len(common),
            introduced=len(introduced), removed=len(removed),
            introduced_assessments=statuses(introduced, new_map), removed_assessments=statuses(removed, old_map),
            common_status_transitions=dict(sorted(transitions.items()))),
        fp_difference=dict(union=len(old_fp), residual=len(new_fp), net=len(new_fp) - len(old_fp),
            retained_fp_frames=len(old_fp & new_fp), added_fp_frames=len(added_fp), removed_fp_frames=len(removed_fp),
            new_output_fp=len(new_fp & introduced), removed_output_fp=len(old_fp & removed),
            common_frames_into_fp=len((new_fp & common) - old_fp),
            common_frames_out_of_fp=len((old_fp & common) - new_fp),
            added_fp_categories=categories(added_fp), new_output_fp_categories=categories(new_fp & introduced)),
        matched_event_ids=dict(union=len(old_matches), residual=len(new_matches),
            retained=len(old_matches & new_matches), added=len(new_matches - old_matches), lost=len(old_matches - new_matches)),
        per_family=families,
        input_sha256={path.relative_to(ROOT).as_posix(): sha(path) for path in sources},
        added_fp_frame_details=[dict(clip_id=frame[0], native_frame_id=frame[1], camera_family=rows[frame]["camera_family"],
            expert_final_selection=category(frame), was_union_output=frame in old,
            old_union_assessment=old_map[frame]["assessment"] if frame in old else None) for frame in sorted(added_fp)],
        removed_fp_frame_details=[dict(clip_id=frame[0], native_frame_id=frame[1], camera_family=rows[frame]["camera_family"],
            still_output=frame in new, new_assessment=new_map[frame]["assessment"] if frame in new else None)
            for frame in sorted(removed_fp)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=EXP / "analysis/fp_frame_changes_v001.json")
    args = parser.parse_args()
    report = compare()
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(output=str(args.output), fp_difference=report["fp_difference"],
                          sha256=sha(args.output)), ensure_ascii=False))
