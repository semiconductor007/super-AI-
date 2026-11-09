"""Pair one missing-side intervention against the frozen development replay."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

import numpy as np


EXP = Path(__file__).resolve().parents[1]
ATTRIBUTION = EXP.parent / "20261109_trajectory_attribution"
CONTROL = ATTRIBUTION / "runs/replay_control_v002"
sys.path.insert(0, str(ATTRIBUTION / "code"))
import replay_masked_table as frozen

h = frozen.h


def repair_missing_sides(video, observations, pool, summary, fit):
    points = sorted((row["native_pts_seconds"], row["detection"]) for row in observations
                    if not row["center_is_padding"] and row["detection"] is not None
                    and row["detection"]["conf"] >= .75)
    times = [t for t, _ in points]
    patched = summary.copy()
    eligible = []
    synthetic = []
    for index, candidate in enumerate(pool):
        original = summary[index]
        if original[27] and original[34]:
            continue
        t = candidate["native_pts_seconds"]
        radius = fit.WINDOW_SECONDS + fit.EPS
        left = points[bisect_left(times, t - radius):bisect_left(times, t)]
        right = points[bisect_right(times, t):bisect_right(times, t + radius)]
        sides = (left[-3:] if not original[27] else [], right[:3] if not original[34] else [])
        if max(map(len, sides)) < 2:
            continue
        row = np.zeros((15, 23))
        for start, side in zip((4, 8), sides):
            for slot, (pts, detection) in enumerate(side, start):
                row[slot, [1, 3, 5, 6]] = (1, pts - t, detection["x"] / video["width"],
                                            detection["y"] / video["height"])
        eligible.append(index)
        synthetic.append(row)

    changed = []
    if not eligible:
        return patched, changed
    fits = fit.augment(np.asarray(synthetic), summary[eligible, :27])
    for index, new_fit in zip(eligible, fits):
        row = patched[index]
        repaired = []
        for name, start in (("left", 27), ("right", 34)):
            if not row[start] and new_fit[start]:
                row[start:start + 7] = new_fit[start:start + 7]
                repaired.append(name)
        if repaired:
            if row[27] and row[34]:
                row[41] = 1
                row[42:44] = row[37:39] - row[30:32]
            changed.append(dict(candidate_id=pool[index]["candidate_id"],
                                frame=pool[index]["native_frame"], sides=repaired))
    return patched, changed


def finish(gap, select, prior, config, video, observations, head):
    added = gap.apply(video, observations, head["events"])
    final, _ = select(added["events"], prior, config)
    return dict(dense_events=head["dense_events"], window_events=head["window_events"],
                union_events=head["events"], gap_events=added["events"], events=final)


def run(output, status):
    allowed, videos, folds, priors, config, select, digests = frozen.load_fixed_inputs()
    frozen.tracked(Path(__file__), digests)
    frozen.tracked(EXP / "protocol_v001.json", digests)
    control_predictions = CONTROL / "predictions_by_video.json"
    control_score = CONTROL / "strict.json"
    frozen.tracked(control_predictions, digests,
                   h.read(CONTROL / "prediction_seal.json")["control_sha256"])
    frozen.tracked(control_score, digests)
    sys.path.insert(0, str(h.RUNTIME))
    import torch
    from participant.dense_context_v001.union_runtime import Runtime, build_inputs
    from participant.event_decision_v001 import trajectory_features
    from participant.masked_gap_v001.runtime import Runtime as Gap

    torch.set_num_threads(1)
    observations = h.grouped_jsonl(h.RESERVOIR / "runtime/observations.jsonl", allowed)
    anchors = h.grouped_jsonl(h.RESERVOIR / "runtime/candidates.jsonl", allowed)
    original_rows = h.read(control_predictions)
    original = {row["video_id"]: row["events"] for row in original_rows}
    assert set(original) == set(observations) == allowed
    paired, changes = dict(original), []
    stages = ("dense_events", "window_events", "union_events", "gap_events", "events")
    for fold in folds:
        weights = h.fold_weights(fold["fold_id"])
        model, gap = Runtime(*weights[:4]), Gap(weights[4])
        for vid in sorted(fold["held_out_video_ids"]):
            video, obs = videos[vid], observations[vid]
            pool, sequence, summary, windows, diagnostics = build_inputs(video, obs, anchors.get(vid, []))
            new_summary, repairs = repair_missing_sides(video, obs, pool, summary, trajectory_features)
            if not repairs:
                continue
            old_detail = h.read(CONTROL / "control" / f"{vid}.json")
            assert pool == old_detail["candidates"] and windows == old_detail["dense_windows"], vid
            old_head = model.predict_from_inputs(video, obs, pool, sequence, summary, windows, diagnostics)
            new_head = model.predict_from_inputs(video, obs, pool, sequence, new_summary, windows, diagnostics)
            before = finish(gap, select, priors[vid], config, video, obs, old_head)
            after = finish(gap, select, priors[vid], config, video, obs, new_head)
            assert all(h.event_identity(before[key]) == h.event_identity(old_detail[key]) for key in stages), vid
            assert h.event_identity(before["events"]) == h.event_identity(original[vid]), vid
            paired[vid] = after["events"]
            changes.append(dict(video_id=vid, source=fold["held_out_family"], repairs=repairs,
                                changed_stages=[key for key in stages if
                                                h.event_identity(before[key]) != h.event_identity(after[key])]))
        log(output, f"Fold {fold['fold_id']}: {len(changes)} clips with repaired inputs so far")

    rows = [dict(video_id=vid, events=events) for vid, events in paired.items()]
    frozen.write_predictions(output, rows)
    scorer = h.load_module("native_fit_temporal_scorer", h.SCORER)
    timeline = h.read(h.RESERVOIR / "training/timeline.json")
    assert set(scorer.validate_timeline(timeline)) == allowed
    before = h.score_predictions(scorer, timeline, original_rows)
    after = h.score_predictions(scorer, timeline, rows)
    archived = h.read(control_score)
    assert all(before[key] == archived[key] for key in ("metrics_on_evaluable_regions", "per_clip",
                                                        "matching", "missed_event_ids"))
    h.write(output / "strict_control.json", before)
    h.write(output / "strict_native_fit.json", after)
    metrics = "metrics_on_evaluable_regions"
    repaired = Counter(side for clip in changes for row in clip["repairs"] for side in row["sides"])
    result = dict(before=before[metrics], after=after[metrics],
                  difference=h.outcome_difference(before, after),
                  repaired_rows=sum(len(clip["repairs"]) for clip in changes),
                  repaired_sides=dict(repaired), changed_clips=changes, frozen_input_sha256=digests)
    h.write(output / "comparison.json", result)
    status.update(control_videos=len(original), replayed_videos=len(changes),
                  paired_time_scores=2, repaired_rows=result["repaired_rows"])
    log(output, f"Strict TP/FP/FN: {before[metrics]} -> {after[metrics]}")


def log(output, line):
    print(line, flush=True)
    with (output / "console.log").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                  python=sys.executable, exit_code=1, image_model_forwards=0,
                  training_runs=0, protected33_used=False, ssh_connections=0)
    try:
        run(output, status)
        status["exit_code"] = 0
    except Exception:
        log(output, traceback.format_exc())
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        h.write(output / "run_status.json", status)
        (output / "exit_code.txt").write_text(f'{status["exit_code"]}\n', encoding="utf-8")


if __name__ == "__main__":
    main()
