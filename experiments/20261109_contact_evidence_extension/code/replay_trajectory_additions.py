"""Measure whether independent trajectory proposals can add useful final events."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np

EXP = Path(__file__).resolve().parents[1]
PREVIOUS = EXP.parent / "20261109_hierarchical_contact"
sys.path.insert(0, str(PREVIOUS / "code"))
from replay_hierarchy import adapt, fixed, score


def run(probe, output):
    started = time.perf_counter()
    probe = probe.resolve()
    allowed, _, _, priors, config, table, digests = fixed.load_fixed_inputs()
    runtime = EXP.parent / ("20261108_branch_consolidation/runs/packet_v001/bundle/version/"
                            "participant/pingpang")
    sys.path.insert(0, str(runtime))
    from participant.event_decision_v001.selection import select_events

    report = fixed.read(probe / "run_status.json")
    margins = np.load(probe / "held_touch_margins.npy", allow_pickle=False)
    fixed.tracked(probe / "held_touch_margins.npy", digests)
    fixed.tracked(probe / "run_status.json", digests)
    ref = fixed.TABLE_RUN / "LOFO/CHANNEL/predictions_by_video.json"
    seal = fixed.read(fixed.TABLE_RUN / "prediction_seal.json")
    fixed.tracked(ref, digests, seal["prediction_sha256"]["LOFO/CHANNEL"])
    base = fixed.read(ref)
    index_path = adapt.EXP / "runs/dataset_v002/dense/index.jsonl"
    fixed.tracked(index_path, digests)
    index = adapt.lines(index_path)
    if len(margins) != len(index) or {row["video_id"] for row in base} != allowed:
        raise ValueError("Frozen replay scope mismatch")
    by_video = {vid: [] for vid in allowed}
    for i, row in enumerate(index):
        if row["view"] == "augmented":
            by_video[row["video_id"]].append((row, margins[i]))
    arms = {"control": base}
    checks = ("at_most_1pct_background", "at_most_5pct_background", "fixed_argmax")
    for name in checks:
        threshold = report["checks"][name]["threshold"]
        arms[name] = []
        for video in base:
            vid, final = video["video_id"], video["events"]
            candidates, probabilities = [], []
            for row, margin in by_video[vid]:
                pts = row["native_pts_seconds"]
                if margin <= threshold or any(abs(pts - ev["pts_seconds"]) < .08 - 1e-12 for ev in final):
                    continue
                p = 1 / (1 + np.exp(threshold - margin))
                candidates.append(row)
                probabilities.append((float(p), float(1 - p), 0.0))
            events = select_events(candidates, probabilities, minimum_separation_seconds=.08)
            added, _ = table(events, priors[vid], config)
            arms[name].append(dict(video_id=vid, events=sorted(final + added, key=lambda r: r["pts_seconds"])))

    h = fixed.h
    timeline = fixed.read(h.RESERVOIR / "training/timeline.json")
    scorer = h.load_module("trajectory_addition_scorer", h.SCORER)
    targets = {r["event_id"] for r in fixed.read(PREVIOUS / "runs/replay_v001/strict_missed_dense_gate.json")
               if r["baseline_dense_gate"] == "dense_rejected_background"}
    results = {}
    output.mkdir(parents=True, exist_ok=False)
    for name, predictions in arms.items():
        arm = output / name
        arm.mkdir()
        fixed.write_predictions(arm, predictions)
        results[name] = {}
        for label, tolerance in (("strict", 0.0), ("40ms", .04)):
            value = score(scorer, timeline, predictions, tolerance)
            fixed.write(arm / f"{label}.json", value)
            results[name][label] = adapt.compact(value)
            if label == "strict":
                results[name]["target_events_recovered"] = len(targets - set(value["missed_event_ids"]))
    fixed.write(output / "summary.json", dict(results=results, input_sha256=digests, seconds=time.perf_counter()-started))
    print({name: (x["strict"]["metrics"], x["40ms"]["metrics"], x["target_events_recovered"])
           for name, x in results.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    run(args.probe, args.output)
