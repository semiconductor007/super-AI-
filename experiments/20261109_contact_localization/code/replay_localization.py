"""Re-localize existing events on sealed development121 trajectories only."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import time

import numpy as np


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL = EXP / "protocol_v001.json"
OUTPUT = EXP / "runs/replay_v001"
SOURCE = {
    "scope": ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
    "native": ROOT / "experiments/20261102_research_foundation/cache/native121/native_index.json",
    "predictions": ROOT / "experiments/20261109_contact_visual_shortlist/runs/lofo_v002/A/predictions_by_video.json",
    "baseline_strict": ROOT / "experiments/20261109_contact_visual_shortlist/runs/lofo_v002/A/strict.json",
    "candidates": ROOT / "experiments/20261108_channel_event_adaptation/runs/dataset_v002/dense/index.jsonl",
    "timeline": ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json",
    "scorer": ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py",
    "trajectory": ROOT / "experiments/20261107_masked_gap_decision/versions/v001/participant/pingpang/participant/gap_contact_v001/proposal.py",
    "implementation": Path(__file__).resolve(),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as out:
        out.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def module(name):
    spec = importlib.util.spec_from_file_location(name, SOURCE[name])
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def protocol():
    config = module("trajectory").CONFIG
    return dict(schema="contact_localization_121.v1", scope="development121 only",
        rule="Keep accepted events and XY; move one native frame only when the whole local near-best kink profile maps to that reliable neighbor.",
        exclusions="No move for gap-synthetic events, missing adjacent reliable observations, source time gaps, sparse/irregular support, ambiguous kink profile, or newly conflicting time.",
        conflict_order="earliest original event first; check the current positions of all other events, including prior relocations",
        fit=dict(config), maximum_support_spacing_seconds=0.080,
        tolerance_seconds=[0.0, 0.040],
        assets={name: dict(path=p.relative_to(ROOT).as_posix(), sha256=sha(p)) for name, p in SOURCE.items()})


def load_candidates(allowed, native, confidence):
    by_video = defaultdict(dict)
    with SOURCE["candidates"].open(encoding="utf-8-sig") as stream:
        for line in stream:
            row = json.loads(line)
            vid = row["video_id"]
            if vid not in allowed:
                raise ValueError("Candidate index includes a non-development video")
            point = row["center_observation"]
            if row["view"] != "augmented" or point["conf"] < confidence:
                continue
            frame = row["native_frame"]
            if frame in by_video[vid] or row["native_pts_seconds"] != native[vid]["pts_seconds"][frame]:
                raise ValueError("Candidate trajectory does not match the original native clock")
            by_video[vid][frame] = row
    return by_video


def propose(event, native, points, ordered, fit, max_spacing):
    frame, clock = event["frame_id"], native["pts_seconds"]
    times, frames = ordered
    cfg = fit.CONFIG
    adjacent = (frame - 1, frame, frame + 1)
    if any(i not in points for i in adjacent) or event["candidate_id"] != points[frame]["physical_candidate_id"]:
        return None, "no_reliable_real_adjacent_center"
    position = bisect_left(frames, frame)
    left = max(bisect_left(times, clock[frame] - cfg["side_context_seconds"] - 1e-9),
               position - cfg["maximum_points_per_side"])
    right = min(bisect_right(times, clock[frame] + cfg["side_context_seconds"] + 1e-9),
                position + 1 + cfg["maximum_points_per_side"])
    if min(position - left, right - position - 1) < cfg["minimum_points_per_side"]:
        return None, "insufficient_support"
    support = frames[left:right]
    if (any(b - a > max_spacing + 1e-9 for a, b in zip(times[left:right], times[left + 1:right]))
            or any(support[0] <= g["before_frame_id"] < g["after_frame_id"] <= support[-1]
                   for g in native["source_pts_gaps"])):
        return None, "noncontiguous_support"
    origin, scale = clock[frame], cfg["side_context_seconds"]
    u = (np.asarray(times[left:right], dtype=np.float64) - origin) / scale
    xy = np.asarray([[points[i]["center_observation"][axis] for axis in ("x", "y")] for i in support]) / native["height"]
    low, high = (clock[frame - 1] - origin) / scale, (clock[frame + 1] - origin) / scale
    smooth, change = fit._fit(u, xy), fit._best_change(u, xy, low, high)
    if smooth is None or change is None:
        return None, "invalid_fit"
    tau, kink, profile = change
    delta = fit._bic(smooth["sse"], xy.size, cfg["h0_parameters"]) - fit._bic(kink["sse"], xy.size, cfg["h1_parameters"])
    if delta < cfg["bic_improvement_minimum"] or math.sqrt(kink["sse"] / xy.size) > cfg["maximum_rmse_image_heights"]:
        return None, "weak_fit"
    if not low + 1e-9 < tau < high - 1e-9:
        return None, "boundary_fit"
    nearest = lambda t: min(adjacent, key=lambda i: (abs(clock[i] - (origin + scale * t)), i))
    target = nearest(tau)
    if target == frame:
        return None, "existing_frame_preferred"
    if any(nearest(boundary) != target for boundary in profile):
        return None, "ambiguous_frame"
    return dict(frame=target, delta_bic=delta, tau_seconds=origin + scale * tau), "proposed"


def match_changes(old, new):
    a = {r["event_id"] for r in old["matching"]["pairs"]}
    b = {r["event_id"] for r in new["matching"]["pairs"]}
    return dict(recovered=len(b - a), lost=len(a - b))


def run():
    frozen = read(PROTOCOL)
    if protocol() != frozen:
        raise ValueError("Frozen sources or configuration changed")
    OUTPUT.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    dev = read(SOURCE["scope"])
    allowed = set(dev["video_ids"])
    native = {r["clip_id"]: r for r in read(SOURCE["native"])["clips"]}
    predictions = read(SOURCE["predictions"])
    if dev["role"] != "development" or len(allowed) != 121 or set(native) != allowed or {r["video_id"] for r in predictions} != allowed:
        raise ValueError("Expected exact frozen development membership")
    fit = module("trajectory")
    spacing = fit.CONFIG["final_spacing_seconds"]
    points = load_candidates(allowed, native, fit.CONFIG["reliable_confidence"])
    baseline, moved, changes, dispositions = [], [], [], Counter()
    for row in predictions:
        vid, events = row["video_id"], row["events"]
        clock = native[vid]["pts_seconds"]
        frames = sorted(points[vid])
        ordered = ([clock[i] for i in frames], frames)
        used = [event["pts_seconds"] for event in events]
        for i, event in enumerate(events):
            original = dict(event, clip_id=vid, native_frame_id=event["frame_id"])
            baseline.append(original)
            proposal, reason = propose(event, native[vid], points[vid], ordered, fit, frozen["maximum_support_spacing_seconds"])
            candidate = dict(original)
            if proposal:
                target = proposal["frame"]
                if any(j != i and abs(clock[target] - t) < spacing - 1e-9 for j, t in enumerate(used)):
                    reason = "new_conflict"
                else:
                    used[i] = clock[target]
                    reason = "moved"
                    candidate.update(frame_id=target, native_frame_id=target, pts_seconds=clock[target])
                    changes.append(dict(clip_id=vid, source_family=native[vid]["camera_family"],
                                        old_frame=event["frame_id"], new_frame=target, **proposal))
            dispositions[reason] += 1
            moved.append(candidate)
        ordered_times = sorted(used)
        if any(b - a < spacing - 1e-9 for a, b in zip(ordered_times, ordered_times[1:])):
            raise ValueError("Minimum event spacing changed")
    if len(baseline) != len(moved) or any((a["x"], a["y"]) != (b["x"], b["y"]) for a, b in zip(baseline, moved)):
        raise ValueError("Event count or coordinates changed")
    for name, rows in (("baseline", baseline), ("localized", moved), ("moves", changes)):
        write(OUTPUT / f"{name}.json", rows)
    write(OUTPUT / "prediction_seal.json", dict(protocol_sha256=sha(PROTOCOL), assets={name: sha(OUTPUT / f"{name}.json")
          for name in ("baseline", "localized", "moves")}))
    elapsed = time.perf_counter() - started

    evaluator = module("scorer")
    timeline = read(SOURCE["timeline"])
    summary = dict(videos=len(allowed), input_events=len(baseline), relocated=len(changes), dispositions=dict(dispositions),
        directions=dict(Counter(str(r["new_frame"] - r["old_frame"]) for r in changes)),
        moved_by_source=dict(Counter(r["source_family"] for r in changes)), replay_wall_seconds=elapsed, comparisons={})
    for name, tolerance in zip(("strict", "40ms"), frozen["tolerance_seconds"]):
        old = evaluator.evaluate(timeline, baseline, tolerance)
        new = evaluator.evaluate(timeline, moved, tolerance)
        if tolerance == 0 and old["metrics_on_evaluable_regions"] != read(SOURCE["baseline_strict"])["metrics_on_evaluable_regions"]:
            raise ValueError("Strict baseline scoring did not reproduce the sealed baseline")
        sources = [dict(source=a["camera_family"], old_f1=a["f1"], new_f1=b["f1"],
                        delta_tp=b["tp"] - a["tp"], delta_fp=b["fp"] - a["fp"])
                   for a, b in zip(old["per_camera_family"], new["per_camera_family"])]
        summary["comparisons"][name] = dict(baseline=old["metrics_on_evaluable_regions"],
            localized=new["metrics_on_evaluable_regions"], events=match_changes(old, new), sources=sources)
        write(OUTPUT / f"{name}_scores.json", dict(baseline=old, localized=new))
    write(OUTPUT / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "comparisons"}, ensure_ascii=False))
    for name, result in summary["comparisons"].items():
        print(name, result["baseline"], result["localized"], result["events"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="seal the rule and inputs without scoring")
    args = parser.parse_args()
    if args.freeze:
        write(PROTOCOL, protocol())
    else:
        run()


if __name__ == "__main__":
    main()
