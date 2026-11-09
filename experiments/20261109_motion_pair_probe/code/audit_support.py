"""Check how often an available native side fit is lost in the existing slots."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from compare_motion import CONTROL, FEATURES, GATES, RES, digest, jsonl, np, read, write


def enough(points, center):
    return (len(points) >= 2 and min(abs(t-center) for t in points) <= .08+1e-6
            and all(0 < b-a <= .08+1e-6 for a,b in zip(points,points[1:])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    paths = [FEATURES/"index.jsonl", FEATURES/"features.npz", RES/"runtime/observations.jsonl",
             CONTROL/"strict.json", GATES/"runs/gates_v001/cases.json"]
    index = {r["candidate_id"]:r for r in jsonl(paths[0])}
    data = np.load(paths[1], allow_pickle=False)
    columns = {name:i for i,name in enumerate(data["summary_names"].tolist())}
    summary = data["summary"]
    times = defaultdict(list)
    for o in jsonl(paths[2]):
        point = o["detection"]
        if not o["center_is_padding"] and point is not None and point["conf"] >= .75:
            times[o["video_id"]].append(o["native_pts_seconds"])
    for points in times.values():
        points.sort()
    counts = defaultdict(Counter)
    by_source = defaultdict(lambda:defaultdict(Counter))
    affected = []

    def record(category, candidate_id):
        c = index.get(candidate_id)
        if c is None:
            counts[category]["without_original_candidate"] += 1
            return
        t = c["native_pts_seconds"]
        points = times[c["video_id"]]
        left = points[bisect_left(points,t-.12-1e-6):bisect_left(points,t)]
        right = points[bisect_right(points,t):bisect_right(points,t+.12+1e-6)]
        native = enough(left,t), enough(right,t)
        f = summary[c["row_index"]]
        cached = bool(f[columns["left_known"]]), bool(f[columns["right_known"]])
        source = c["camera_family"]
        for counter in (counts[category], by_source[category][source]):
            counter["comparable"] += 1
            counter["native_both"] += all(native)
            counter["cached_both"] += all(cached)
            counter["native_both_missing_in_cache"] += all(native) and not all(cached)
        if all(native) and not all(cached):
            affected.append(dict(category=category,candidate_id=candidate_id,
                                 source=source,cached_sides=cached,
                                 left_native=len(left),right_native=len(right)))

    for miss in read(paths[4]):
        candidates = miss["dense"]["candidates"]
        best = min(candidates,key=lambda x:(-x["probabilities"][0],x["frame"]),default=None)
        record("miss_at_best_dense_frame", best["candidate_id"] if best else None)
    scores = read(paths[3])
    hit_ids = {r["prediction_id"] for r in scores["matching"]["pairs"]}
    for row in scores["event_outcomes"]:
        if row["prediction_id"] in hit_ids:
            c = index.get(row["candidate_id"])
            record("matched_output_frame", row["candidate_id"] if c and
                   c["native_frame"]==row["frame_id"] and c["video_id"]==row["clip_id"] else None)
    write(args.output,dict(counts=counts, by_source=by_source, affected=affected,
                          input_sha256={path.name:digest(path) for path in paths},
                          causal_claim=False, rescoring=False))
    print(dict(counts))


if __name__ == "__main__":
    main()
