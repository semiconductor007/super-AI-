"""Describe table context on fixed development121 misses and matched backgrounds."""

from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from table_context import FEATURE_NAMES, features


EXPERIMENTS = Path(__file__).resolve().parents[2]
CHANNEL = EXPERIMENTS / "20261108_channel_event_adaptation/runs/dataset_v002/dense"
RESERVOIR = EXPERIMENTS / "20261103_dual_path_rebuild/runs/reservoir_v001"
CASES = EXPERIMENTS / "20261109_hierarchical_contact/runs/replay_v001/strict_missed_dense_gate.json"
REPLACEMENTS = EXPERIMENTS / "20261107_pose_decode_channels/runs/channel_fallback_replay_v001/replacements.json"
TABLE = EXPERIMENTS / "20261108_table_prior_potential/runs/table_prediction_evaluation_v001"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def load_observations(allowed):
    changes = {r["video_id"]: {c["native_frame"]: c for c in r["changes"]} for r in read(REPLACEMENTS)}
    result = defaultdict(list)
    for row in rows(RESERVOIR / "runtime/observations.jsonl"):
        vid = row["video_id"]
        assert vid in allowed
        change = changes[vid].pop(row["native_frame"], None)
        if change:
            assert change["old"] == row["detection"] and change["native_pts_seconds"] == row["native_pts_seconds"]
            row = dict(row, detection=change["new"])
        result[vid].append(row)
    assert set(result) == set(changes) == allowed and not any(changes.values())
    return result


def matched_backgrounds(cases, candidates, timeline):
    backgrounds = set(read(CHANNEL / "supervision.json")["background_indices"])
    seen = set()
    pairs = []
    for case in cases:
        vid = case["video_id"]
        start, stop = timeline[case["event_id"]]
        candidates_in_video = candidates[vid]
        positive = min((r for r in candidates_in_video if start <= r["native_frame"] <= stop),
                       key=lambda r: (abs(r["native_frame"] - (start + stop) / 2), r["native_frame"]))
        conf = positive["center_observation"]["conf"]
        pts = positive["native_pts_seconds"]
        negative = min((r for r in candidates_in_video if r["row_index"] in backgrounds
                        and r["row_index"] not in seen),
                       key=lambda r: (abs(r["center_observation"]["conf"] - conf),
                                      abs(r["native_pts_seconds"] - pts), r["row_index"]), default=None)
        if negative is not None:
            seen.add(negative["row_index"])
            pairs.append((vid, positive["row_index"], negative["row_index"],
                          abs(negative["center_observation"]["conf"] - conf),
                          abs(negative["native_pts_seconds"] - pts)))
    return pairs


def coverage(all_videos, source_by_video, priors):
    totals = Counter(source_by_video[vid] for vid in all_videos)
    usable = Counter(source_by_video[vid] for vid in all_videos if priors[vid]["usable"])
    return {source: [usable[source], count] for source, count in sorted(totals.items())}


def summarize_pairs(pairs):
    measurements = {}
    for column, available_column in {2: 0, 3: 0, 4: 0, 7: 5, 8: 6, 9: 5, 10: 6}.items():
        usable = [(pos[column], neg[column]) for pos, neg in pairs
                  if pos[available_column] and neg[available_column]]
        if usable:
            positive, negative = np.asarray(usable).T
            delta = positive - negative
            measurements[FEATURE_NAMES[column]] = dict(
                n=len(delta), positive_median=float(np.median(positive)), negative_median=float(np.median(negative)),
                paired_delta_median=float(np.median(delta)),
                positive_greater_equal_lower=[int((delta > 1e-7).sum()), int((abs(delta) <= 1e-7).sum()),
                                              int((delta < -1e-7).sum())])
    return measurements


def main():
    allowed = set(read(EXPERIMENTS / "20261102_research_foundation/data/development_videos.json")["video_ids"])
    videos = {v["clip_id"]: v for v in read(RESERVOIR / "runtime/videos.json")["clips"]}
    sources = read(RESERVOIR / "metadata/video_groups.json")
    clips = read(RESERVOIR / "training/timeline.json")["clips"]
    assert len(allowed) == 121 and set(videos) == set(sources) == {c["clip_id"] for c in clips} == allowed
    timeline = {event["event_id"]: event["frame_interval"] for clip in clips for event in clip["events"]}
    cases = [c for c in read(CASES) if c["baseline_dense_gate"] == "dense_rejected_background"]
    assert len(cases) == 55 and all(c["source"] == sources[c["video_id"]] for c in cases)

    candidates = {vid: [] for vid in allowed}
    observations = load_observations(allowed)
    for row in rows(CHANNEL / "index.jsonl"):
        assert row["video_id"] in allowed
        if row["view"] == "augmented":
            candidates[row["video_id"]].append(row)
    assert sum(map(len, candidates.values())) == 17559
    for vid, group in candidates.items():
        by_frame = {row["native_frame"]: row for row in observations[vid]}
        for candidate in group:
            obs = by_frame[candidate["native_frame"]]
            assert obs["native_pts_seconds"] == candidate["native_pts_seconds"]
            assert all(obs["detection"][k] == candidate["center_observation"][k] for k in ("x", "y", "conf"))

    pairs = matched_backgrounds(cases, candidates, timeline)
    output = dict(misses=len(cases), same_video_matches=len(pairs), arms={})
    for model in ("COCO", "LOFO"):
        priors = {r["video_id"]: r["prior"] for r in read(TABLE / model / "CHANNEL/prior_receipts.json")}
        assert set(priors) == allowed
        values = {}
        for vid, group in candidates.items():
            matrix = features(videos[vid], observations[vid], group, priors[vid])
            assert np.isfinite(matrix).all() and (matrix[:, 0] == priors[vid]["usable"]).all()
            values.update((candidate["row_index"], row) for candidate, row in zip(group, matrix))
        usable = [(vid, p, n, dc, dt) for vid, p, n, dc, dt in pairs if priors[vid]["usable"]]
        features_in_pair = [(values[p], values[n]) for _, p, n, _, _ in usable]
        both_inside = [(p, n) for p, n in features_in_pair if p[4] >= 0 and n[4] >= 0]
        output["arms"][model] = dict(video_coverage_by_source=coverage(allowed, sources, priors),
            miss_coverage_by_source=coverage([c["video_id"] for c in cases], sources, priors),
            matched_pairs=len(usable), pairs_by_source=dict(Counter(sources[vid] for vid, *_ in usable)),
            median_confidence_delta=float(np.median([p[3] for p in usable])) if usable else None,
            median_pts_delta_seconds=float(np.median([p[4] for p in usable])) if usable else None,
            features=summarize_pairs(features_in_pair), both_inside_pairs=len(both_inside),
            both_inside_features=summarize_pairs(both_inside))
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
