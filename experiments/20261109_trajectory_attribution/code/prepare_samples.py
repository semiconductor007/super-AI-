"""Freeze and anonymize 48 source-balanced cases for trajectory attribution."""
import argparse
from collections import Counter, defaultdict
import importlib.util
from pathlib import Path
import time

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261108_local_visual_probe/code/prepare_probe.py"
spec = importlib.util.spec_from_file_location("previous_visual_probe", PREVIOUS)
previous = importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
read, save, sha = previous.read, previous.save, previous.sha


def choose(pool, quotas, seed):
    selected = []
    source_counts = Counter()
    stratum_counts = Counter()
    clips = Counter()
    for stratum, count in quotas:
        for _ in range(count):
            eligible = [
                row for row in pool if row["stratum"] == stratum
                and all(item["clip_id"] != row["clip_id"]
                        or abs(item["center_seconds"] - row["center_seconds"]) > 0.8 + 1e-8
                        for item in selected)
            ]
            if not eligible:
                raise ValueError(f"Cannot meet frozen quota for {stratum}")
            item = min(eligible, key=lambda row: (
                stratum_counts[row["stratum"], row["source"]],
                source_counts[row["source"]], clips[row["clip_id"]],
                previous.digest(seed, "sample", stratum, row["stable_id"]),
            ))
            selected.append(item)
            source_counts[item["source"]] += 1
            stratum_counts[stratum, item["source"]] += 1
            clips[item["clip_id"]] += 1
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    start = time.perf_counter()
    protocol_path = EXP / "protocol_v001.json"
    protocol = read(protocol_path)
    seed = protocol["seed"]
    paths = {**previous.PATHS, "protocol": protocol_path}
    allowed = set(read(paths["allowed"])["video_ids"])
    timeline = {row["clip_id"]: row for row in read(paths["timeline"])["clips"]}
    videos = {row["clip_id"]: row for row in read(paths["videos"])["clips"]}
    native = {row["clip_id"]: row for row in read(paths["native_index"])["clips"]}
    assert len(allowed) == 121 and set(timeline) == set(videos) == set(native) == allowed

    import json
    observations = defaultdict(dict)
    with paths["observations"].open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            vid = row["video_id"]
            assert vid in allowed
            if not row["center_is_padding"]:
                fid = row["native_frame"]
                assert abs(row["native_pts_seconds"] - videos[vid]["pts_seconds"][fid]) < 1e-8
                observations[vid][fid] = row
    score = read(paths["strict"])
    assert tuple(score["metrics_on_evaluable_regions"][k] for k in ("tp", "fp", "fn")) == (593, 116, 87)
    assert {row["clip_id"] for row in score["per_clip"]} == allowed
    predictions = {row["video_id"]: {p["candidate_id"]: p for p in row["events"]}
                   for row in read(paths["predictions_by_video"])}
    assert set(predictions) == allowed
    pairs = {row["prediction_id"]: row["event_id"] for row in score["matching"]["pairs"]}
    events = {event["event_id"]: (vid, event) for vid, clip in timeline.items() for event in clip["events"]}
    pool = []
    for eid in score["missed_event_ids"]:
        vid, event = events[eid]
        lo, hi = event["frame_interval"]
        has_point = any(lo <= fid <= hi and row["detection"] is not None
                        and row["detection"]["conf"] >= 0.75
                        for fid, row in observations[vid].items())
        times = videos[vid]["pts_seconds"]
        mid = sum(event["pts_interval_seconds"]) / 2
        center = min(range(lo, hi + 1), key=lambda fid: (abs(times[fid] - mid), fid))
        pool.append(dict(stable_id=f"event:{eid}", stratum="fn_observed" if has_point else "fn_unobserved",
                         category="fn", clip_id=vid, source=timeline[vid]["camera_family"],
                         center_frame=center, center_seconds=times[center], event=event))
    for pred in score["event_outcomes"]:
        vid, fid, pid = pred["clip_id"], pred["frame_id"], pred["prediction_id"]
        actual = predictions[vid][pred["candidate_id"]]
        assert all(pred[key] == value for key, value in actual.items())
        if pid in pairs:
            stratum = "tp"
        elif pred["assessment"] == "fp_in_evaluable_range":
            hit = any(event["kind"] == "racket_hit" and not event.get("exclusion_reasons")
                      and event["frame_interval"][0] <= fid <= event["frame_interval"][1]
                      for event in timeline[vid]["events"])
            stratum = "hit_fp" if hit else "other_fp"
        else:
            continue
        pool.append(dict(stable_id=f"prediction:{pid}", stratum=stratum, category=stratum,
                         clip_id=vid, source=timeline[vid]["camera_family"],
                         center_frame=fid, center_seconds=pred["pts_seconds"], prediction=pred,
                         matched_event_id=pairs.get(pid)))
    inventory = Counter(row["stratum"] for row in pool)
    quota = protocol["quotas"]
    unobserved = max(min(6, inventory["fn_unobserved"]), quota["fn"] - inventory["fn_observed"])
    sample = choose(pool, [
        ("fn_unobserved", unobserved), ("fn_observed", quota["fn"] - unobserved),
        ("hit_fp", quota["hit_fp"]), ("other_fp", quota["other_fp"]), ("tp", quota["tp"]),
    ], seed)
    groups = [[], [], []]
    for category in quota:
        items = sorted((row for row in sample if row["category"] == category),
                       key=lambda row: previous.digest(seed, "distribute", "", row["stable_id"]))
        for index, row in enumerate(items):
            row["review_id"] = "Q" + previous.digest(seed, "anonymous", "", row["stable_id"])[:8].upper()
            groups[index % 3].append(row)
    assert len({row["review_id"] for row in sample}) == 48 and all(len(group) == 16 for group in groups)

    media = {}
    for vid in sorted({row["clip_id"] for row in sample}):
        path = previous.MEDIA / native[vid]["path"]
        actual = sha(path)
        assert actual == native[vid]["media_sha256"] == videos[vid]["media_sha256"] == timeline[vid]["media_sha256"]
        media[vid] = dict(path=str(path), sha256=actual, bytes=path.stat().st_size)
    plan = []
    radius = protocol["review_window_seconds"]
    for item in sample:
        vid, center = item["clip_id"], item["center_seconds"]
        times, width, height = (videos[vid][k] for k in ("pts_seconds", "width", "height"))
        frames = [fid for fid, timestamp in enumerate(times) if abs(timestamp - center) <= radius + 1e-8]
        nearby = [row for row in observations[vid].values() if row["detection"] is not None
                  and abs(row["native_pts_seconds"] - center) <= radius + 0.25]
        side = min(max(224, round(0.42 * height)), width, height)
        roi = []
        for fid in frames:
            closest = min(nearby, key=lambda row: abs(row["native_pts_seconds"] - times[fid]), default=None)
            x, y = ((closest["detection"]["x"], closest["detection"]["y"]) if closest else (width/2, height/2))
            left = min(max(0, round(x-side/2)), width-side)
            top = min(max(0, round(y-side/2)), height-side)
            roi.append(dict(frame_id=fid, xyxy=[left, top, left+side, top+side]))
        plan.append(dict(review_id=item["review_id"], clip_id=vid, center_seconds=center,
                         center_frame=item["center_frame"], media=media[vid], width=width, height=height,
                         frame_ids=frames, pts_seconds=[times[fid] for fid in frames],
                         relative_seconds=[times[fid]-center for fid in frames], roi=roi))

    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=False)
    save(run/"secret/sample48.json", sample)
    save(run/"secret/render_plan.json", plan)
    save(run/"secret/input_seal.json", dict(
        inputs={name: dict(path=str(path), sha256=sha(path)) for name, path in paths.items()},
        media=media, prior_helper_sha256=sha(PREVIOUS), prepare_sha256=sha(Path(__file__))))
    for index, group in enumerate(groups, 1):
        ordered = sorted(group, key=lambda row: previous.digest(seed, "display", "", row["stable_id"]))
        save(run/f"blind/group{index}.json", [row["review_id"] for row in ordered])
    summary = dict(schema="trajectory_attribution_sample.v1", pool=dict(inventory),
                   sample=dict(Counter(row["stratum"] for row in sample)),
                   sources=len({row["source"] for row in sample}), videos=len(media),
                   frame_count=sum(len(row["frame_ids"]) for row in plan),
                   sample_sha256=sha(run/"secret/sample48.json"),
                   plan_sha256=sha(run/"secret/render_plan.json"),
                   elapsed_seconds=time.perf_counter()-start)
    save(run/"preparation_receipt.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
