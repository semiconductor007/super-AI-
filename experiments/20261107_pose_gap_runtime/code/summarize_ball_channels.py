"""Summarize one completed native121 diagnostic without fitting or rescoring.

The fixed ten-event cohort comes from the existing pre-gap dense-chain error
inventory. New points inside its intervals are observation availability only;
neither the event type nor the coordinate has thereby been validated.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
INVENTORY = ROOT / "experiments/20261107_event_decision_reset/analysis/error_inventory_v001.json"
INDEX = ROOT / "experiments/20261102_research_foundation/cache/native121/native_index.json"
ALLOWED = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
ARMS = ("ch0", "ch1", "ch2", "mean", "any_channel")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(data)
    return digest.hexdigest()


def state(point):
    return "none" if point is None else "low_confidence" if point["conf"] < .75 else "reliable"


def distribution(values):
    return dict(count=len(values), minimum=float(min(values)), median=float(np.median(values)),
        p90=float(np.percentile(values, 90)), p99=float(np.percentile(values, 99)),
        maximum=float(max(values))) if values else dict(count=0)


def empty_group():
    return dict(frames=0, arms={arm:Counter() for arm in ARMS}, common=Counter(),
        any_multicomponent_frames=0, mean_multicomponent_frames=0,
        presence_disagreements=0, averaging_counts=Counter(),
        distance_px=[], distance_height=[], mean_ch1_distance_px=[])


def update(group, row, states, points, height):
    group["frames"] += 1
    for arm in ARMS:
        group["arms"][arm][states[arm]] += 1
    if states["ch1"] != "unavailable":
        group["common"]["frames"] += 1
        group["common"]["ch1_" + states["ch1"] + "__mean_" + states["mean"]] += 1
        group["common"]["ch1_" + states["ch1"] + "__any_" + states["any_channel"]] += 1
        if points["ch1"] is not None and points["mean"] is not None:
            group["mean_ch1_distance_px"].append(math.hypot(
                points["ch1"]["x"] - points["mean"]["x"], points["ch1"]["y"] - points["mean"]["y"]))
    group["any_multicomponent_frames"] += any(s["component_count"] > 1 for s in row["samples"])
    group["mean_multicomponent_frames"] += len(row["components"]) > 1
    group["presence_disagreements"] += row["detection_presence_disagreement"]
    group["averaging_counts"][str(row["averaging_count"])] += 1
    if row["maximum_center_disagreement_px"] is not None:
        value = row["maximum_center_disagreement_px"]
        group["distance_px"].append(value)
        group["distance_height"].append(value / height)


def finish(group):
    result = {k:v for k,v in group.items() if k not in ("distance_px", "distance_height", "mean_ch1_distance_px", "arms")}
    result["arms"] = {}
    for arm, counts in group["arms"].items():
        available = group["frames"] - counts["unavailable"]
        observed = counts["low_confidence"] + counts["reliable"]
        result["arms"][arm] = dict(counts=dict(counts), available_target_frames=available,
            observed_frames=observed, observation_fraction=observed / available if available else None,
            reliable_fraction=counts["reliable"] / available if available else None,
            ratio_meaning="Availability over frames with this arm, not detection accuracy")
    result["cross_channel_center_disagreement_px"] = distribution(group["distance_px"])
    result["cross_channel_center_disagreement_over_height"] = distribution(group["distance_height"])
    result["mean_vs_ch1_center_displacement_px"] = distribution(group["mean_ch1_distance_px"])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", type=Path, required=True,
        help="Collected completed ball_channels directory")
    parser.add_argument("--output", type=Path, default=EXP / "analysis/ball_channels_result_v001.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Keep the original summary; use a new output path")
    summary = read(args.probe / "summary.json")
    run_status = read(args.probe / "run_status.json")
    assert run_status["status"] == "completed" and run_status["exit_code"] == 0
    assert summary["videos"] == 121 and summary["frames"] == 19778
    assert summary["labels_read"] is False and summary["event_predictions_written"] is False
    for name, digest in summary["outputs_sha256"].items():
        assert sha(args.probe / name) == digest
    allowed = set(read(ALLOWED)["video_ids"])
    clips = {v["clip_id"]:v for v in read(INDEX)["clips"]}
    assert len(allowed) == len(clips) == 121 and allowed == set(clips)
    errors = read(INVENTORY)
    cohort = [v for v in errors["fn_details"] if v["stage"] == "candidate_coverage_absent"]
    assert len(cohort) == 10 and all(v["video_id"] in allowed for v in cohort)
    cohort_by_video = defaultdict(list)
    for event in cohort:
        cohort_by_video[event["video_id"]].append(event)
    cohort_rows = defaultdict(list)
    aggregate = empty_group()
    groups, per_video = defaultdict(empty_group), defaultdict(empty_group)
    tails = []
    history_comparison = Counter()
    for video in summary["per_video"]:
        assert video["video_id"] in allowed
        for name, count in video["comparison_counts"].items():
            if name.startswith("historical_"):
                history_comparison[name] += count
    with (args.probe / "native_frame_channels.jsonl").open("r", encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            vid, frame = row["video_id"], row["native_frame"]
            assert vid in allowed
            clip = clips[vid]
            assert frame == per_video[vid]["frames"]
            assert abs(row["native_pts_seconds"] - clip["pts_seconds"][frame]) < 1e-8
            samples = {s["channel"]:s for s in row["samples"]}
            assert len(samples) == len(row["samples"]) == row["averaging_count"]
            states, points = {}, {}
            for c in range(3):
                key = "ch" + str(c)
                points[key] = samples[c]["all_pixel"] if c in samples else None
                states[key] = state(points[key]) if c in samples else "unavailable"
            points["mean"] = row["all_pixel"]
            states["mean"] = state(points["mean"])
            observed = [s["all_pixel"] for s in samples.values() if s["all_pixel"] is not None]
            states["any_channel"] = "reliable" if any(p["conf"] >= .75 for p in observed) else "low_confidence" if observed else "none"
            for group in (aggregate, groups[clip["camera_family"]], per_video[vid]):
                update(group, row, states, points, clip["height"])
            if frame >= clip["frame_count"] - 2:
                tails.append(dict(video_id=vid, native_frame=frame, final_frame=frame == clip["frame_count"] - 1,
                    averaging_count=row["averaging_count"], available_channels=row["available_channels"],
                    states=states, mean_point=points["mean"], existing_windows_only=True))
            for event in cohort_by_video[vid]:
                lo, hi = event["frame_interval"]
                if lo <= frame <= hi:
                    cohort_rows[event["event_id"]].append(dict(native_frame=frame,
                        pts_seconds=row["native_pts_seconds"], states=states, mean=points["mean"],
                        channels={str(c):s["all_pixel"] for c,s in samples.items()},
                        maximum_center_disagreement_px=row["maximum_center_disagreement_px"]))
    assert aggregate["frames"] == 19778 and set(per_video) == allowed
    for vid, values in per_video.items():
        assert values["frames"] == clips[vid]["frame_count"]
    detail = []
    for event in cohort:
        selected = cohort_rows[event["event_id"]]
        lo, hi = event["frame_interval"]
        assert len(selected) == hi - lo + 1
        reliable = {arm:[r["native_frame"] for r in selected if r["states"][arm] == "reliable"] for arm in ARMS}
        available = {arm:[r["native_frame"] for r in selected if r["states"][arm] in ("reliable", "low_confidence")] for arm in ARMS}
        detail.append(dict(event_id=event["event_id"], video_id=event["video_id"], camera_family=event["camera_family"],
            frame_interval=event["frame_interval"], reliable_frames=reliable, observed_frames=available,
            new_mean_reliable_over_same_forward_ch1=bool(reliable["mean"]) and not reliable["ch1"],
            new_any_reliable_over_same_forward_ch1=bool(reliable["any_channel"]) and not reliable["ch1"],
            rows=selected))
    result = dict(schema="native121_ball_channels_diagnostic_summary_v001",
        created_at=datetime.now(timezone.utc).isoformat(),
        scope="One completed frozen121 diagnostic; no parameter sweep, event predictions or F1 recomputation",
        input_sha256={"probe_summary":sha(args.probe / "summary.json"),
            "probe_status":sha(args.probe / "run_status.json"), **summary["outputs_sha256"],
            "development_ids":sha(ALLOWED), "native_index":sha(INDEX), "fixed_error_inventory":sha(INVENTORY),
            "analysis_source":sha(Path(__file__))},
        aggregate=finish(aggregate),
        by_camera_family={k:finish(v) for k,v in sorted(groups.items())},
        by_video={k:finish(v) for k,v in sorted(per_video.items())},
        historical_vs_new_ch1=dict(history_comparison),
        tail_summary=dict(two_final_frames=len(tails), last_frames=sum(r["final_frame"] for r in tails),
            last_frame_states={arm:dict(Counter(r["states"][arm] for r in tails if r["final_frame"])) for arm in ARMS},
            records=tails, interpretation="The final frame only has the already-computed ch2 view; this is absent ch1 coverage, not a verified recovered contact."),
        fixed_no_candidate10=dict(event_count=10, cohort_origin="Pre-gap dense+window100 FN; these are not necessarily all still missed after masked-gap",
            events_with_reliable_observation={arm:sum(bool(e["reliable_frames"][arm]) for e in detail) for arm in ARMS},
            events_with_any_observation={arm:sum(bool(e["observed_frames"][arm]) for e in detail) for arm in ARMS},
            new_mean_reliable_over_same_forward_ch1=sum(e["new_mean_reliable_over_same_forward_ch1"] for e in detail),
            new_any_reliable_over_same_forward_ch1=sum(e["new_any_reliable_over_same_forward_ch1"] for e in detail),
            events=detail,
            interpretation="A point in an annotated time interval is not a verified ball location or contact event. No spatial GT, classifier rerun or rematching is performed."),
        runtime=dict(model_calls=summary["model_calls"], warmup_calls=summary["warmup_calls"],
            prepare_seconds=summary["prepare_seconds"], diagnostic_wall_seconds=summary["diagnostic_wall_seconds"],
            peak_pending_heatmap_targets=summary["peak_pending_heatmap_targets"], official_fps=None),
        operations=dict(new_model_forwards=0, training=0, event_scoring=0, threshold_search=False,
            protected33_read=False, gpu_or_ssh=False),
        limitations=["None includes out-of-view and genuinely unobservable frames; reduction is not a lower true-ball miss rate.",
            "Reliable means peak>=0.75 only, not calibrated correctness.",
            "Any-channel availability is a diagnostic union, not an implemented trajectory selector.",
            "Averaging can reduce peaks or combine different locations; more/fewer points does not establish accuracy.",
            "Compare identical native frames for ch1 versus mean; final-frame ch1 absence is reported separately.",
            "Source families are approximate camera groups; this is already-used development data."])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(dict(aggregate=result["aggregate"], fixed10={k:v for k,v in result["fixed_no_candidate10"].items() if k != "events"}), ensure_ascii=False))


if __name__ == "__main__":
    main()
