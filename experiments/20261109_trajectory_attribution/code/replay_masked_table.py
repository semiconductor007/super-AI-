"""Replay frozen MASKED_TABLE source folds from the original native 2D cache."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
CHANNEL = ROOT / "experiments/20261107_pose_decode_channels"
TABLE = ROOT / "experiments/20261108_table_prior_potential"
TABLE_RUN = TABLE / "runs/table_prediction_evaluation_v001"
TABLE_REF = TABLE_RUN / "LOFO/MASKED"
CHANNEL_PROTOCOL = CHANNEL / "analysis/channel_fallback_protocol_v001.json"


def load_helper():
    import importlib.util

    path = CHANNEL / "code/channel_fallback_replay.py"
    spec = importlib.util.spec_from_file_location("existing_channel_replay", path)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    return helper


h = load_helper()
read, write, sha = h.read, h.write, h.sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def tracked(path, digests, expected=None):
    digest = sha(path)
    require(expected is None or digest == expected, f"Frozen SHA256 changed: {path}")
    digests[h.relative(path)] = digest
    return digest


def load_fixed_inputs():
    digests = {}
    for path in (Path(__file__), Path(h.__file__), CHANNEL_PROTOCOL, TABLE_RUN / "prediction_seal.json"):
        tracked(path, digests)
    frozen = read(CHANNEL_PROTOCOL)["input_source_sha256"]
    runtime_prefix = h.relative(h.RUNTIME) + "/"
    weights = [path for fold_id in range(10) for path in h.fold_weights(fold_id)]
    runtime = [h.ALLOW, h.SCORER, h.UNION, h.MASKED / "predictions_by_video.json"]
    runtime += [h.RESERVOIR / name for name in (
        "runtime/candidates.jsonl", "runtime/observations.jsonl", "runtime/videos.json",
        "splits/lofo_by_video.json", "training/timeline.json")]
    runtime += [ROOT / path for path in frozen if path.startswith(runtime_prefix) and path.endswith(".py")]
    for path in runtime + weights:
        tracked(path, digests, frozen[h.relative(path)])
    seal = read(TABLE_RUN / "prediction_seal.json")
    for path, expected in seal["source_sha256"].items():
        tracked(ROOT / path, digests, expected)
    tracked(TABLE_REF / "predictions_by_video.json", digests, seal["prediction_sha256"]["LOFO/MASKED"])
    tracked(TABLE_REF / "strict.json", digests)
    allowed = set(read(h.ALLOW)["video_ids"])
    videos = {v["clip_id"]: v for v in read(h.RESERVOIR / "runtime/videos.json")["clips"]}
    folds = read(h.RESERVOIR / "splits/lofo_by_video.json")["folds"]
    members = [vid for fold in folds for vid in fold["held_out_video_ids"]]
    require(len(allowed) == len(members) == 121 and set(videos) == set(members) == allowed,
            "Expected exact development121 membership in videos and folds")
    require({f["fold_id"] for f in folds} == set(range(10)), "Expected ten frozen source folds")

    # Rebuild from the already validated, sealed held-out anchors, using the same prior API.
    evidence_path = TABLE / "runs/table_evidence_v001/table_evidence.json"
    tracked(evidence_path, digests, seal["input_sha256"][h.relative(evidence_path)])
    evidence = {r["video_id"]: r for r in read(evidence_path)["videos"]}
    require(set(evidence) == allowed, "Table evidence scope differs")
    rows = []
    for fold in folds:
        suffix = f"/folds/{fold['fold_id']:02d}/anchor_predictions.jsonl"
        [anchor_path] = [path for path in seal["input_sha256"] if path.endswith(suffix)]
        tracked(ROOT / anchor_path, digests, seal["input_sha256"][anchor_path])
        fold_rows = [json.loads(line) for line in (ROOT / anchor_path).read_text(encoding="utf-8").splitlines()]
        require(Counter(r["video_id"] for r in fold_rows) ==
                Counter({vid: 3 for vid in fold["held_out_video_ids"]}) and
                {r["camera_family"] for r in fold_rows} == {fold["held_out_family"]},
                "Table anchors differ from frozen source fold")
        rows.extend(fold_rows)
    sys.path.insert(0, str(TABLE / "code"))
    import evaluate_table_predictions as table_eval

    config = table_eval.h.prior_api.Config()
    require(config.__dict__ == seal["prior_config"], "Table prior config differs")
    priors = table_eval.build_priors(rows, evidence, videos, config)
    return allowed, videos, folds, priors, config, table_eval.h.prior_api.select, digests


def load_variants(path, allowed):
    variants = defaultdict(list)
    seen = set()
    for variant in read(path)["variants"] if path else ():
        name, vid, edits = variant["variant_id"], variant["video_id"], variant["edits"]
        require(isinstance(name, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", name)
                and name.casefold() not in seen, f"Invalid or duplicate variant_id: {name!r}")
        require(vid in allowed and isinstance(edits, list), f"Invalid video or edits: {name}")
        seen.add(name.casefold())
        variants[vid].append(variant)
    require(path is None or variants, "Variant file is empty")
    return variants


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def replace_observations(video, observations, edits):
    by_frame = {r["native_frame"]: i for i, r in enumerate(observations) if not r["center_is_padding"]}
    updated = list(observations)
    changes, seen = [], set()
    for edit in edits:
        frame = edit["native_frame"]
        require(type(frame) is int and frame in by_frame and frame not in seen,
                f"Duplicate frame or no original native observation row: {video['clip_id']}:{frame}")
        seen.add(frame)
        index = by_frame[frame]
        row = observations[index]
        original = row["detection"]
        if set(edit) == {"native_frame", "detection"} and edit["detection"] is None:
            detection = None
        else:
            require({"native_frame", "x", "y"} <= set(edit) <= {"native_frame", "x", "y", "conf"},
                    f"Expected x, y and optional conf at frame {frame}")
            x, y = edit["x"], edit["y"]
            conf = edit.get("conf", original["conf"] if original is not None else None)
            require(finite(x) and 0 <= x < video["width"] and finite(y) and 0 <= y < video["height"],
                    f"Coordinates outside native image at frame {frame}")
            require(finite(conf) and 0 <= conf <= 1, f"Explicit valid conf required at frame {frame}")
            detection = dict(x=x, y=y, conf=conf)
        updated[index] = dict(row, detection=detection)
        changes.append(dict(native_frame=frame, native_pts_seconds=row["native_pts_seconds"],
                            input_frame=row["input_frame"], before=original, after=detection))
    return updated, changes


def replay(video, observations, dense, gap, prior, config, select, output):
    anchors = h.replay_capture(video, observations, output)
    head = dense.predict(video, observations, anchors)
    added = gap.apply(video, observations, head["events"])
    final, table = select(added["events"], prior, config)
    return dict(
        video_id=video["clip_id"], p1_candidates=anchors, candidates=head["candidates"],
        candidate_diagnostics=head["candidate_diagnostics"], dense_windows=head["windows"],
        dense_probabilities=head["probabilities"].tolist(), dense_events=head["dense_events"],
        window_parent_rows=head["parent_rows"], window_context=head["old_windows"],
        window_presence_probabilities=head["presence_probabilities"].tolist(),
        window_location_logits=head["location_logits"].tolist(), window_events=head["window_events"],
        union_events=head["events"], gap_events=added["events"], gap_receipt=added["receipt"],
        table_receipt=table, events=final)


def compare_stages(control, variant):
    def stage_values(result):
        gap = result["gap_receipt"]
        identity = h.event_identity
        return dict(
            p1_candidates=result["p1_candidates"], candidate_pool=result["candidates"],
            event_head_scores=(result["dense_probabilities"], result["window_presence_probabilities"],
                               result["window_location_logits"]),
            expert_selections=(identity(result["dense_events"]), identity(result["window_events"])),
            union_selection=identity(result["union_events"]), gap_proposals=gap["proposals"],
            gap_classification=gap["decisions"], gap_admission=identity(result["gap_events"]),
            table_selection=identity(result["events"]))

    before, after = stage_values(control), stage_values(variant)
    changes = {}
    for stage in before:
        changes[stage] = before[stage] != after[stage]
    events_before, events_after = h.event_identity(control["events"]), h.event_identity(variant["events"])
    return dict(changed_stages=changes, first_downstream_change=next((s for s in changes if changes[s]), None),
                final_removed=[event for event in events_before if event not in events_after],
                final_added=[event for event in events_after if event not in events_before],
                whole_clip_summary=True)


def video_scores(result, vid):
    events = [row for row in result["event_outcomes"] if row["clip_id"] == vid]
    ids = {row["prediction_id"] for row in events}
    return dict(
        metrics=next(row for row in result["per_clip"] if row["clip_id"] == vid),
        matching_pairs=[row for row in result["matching"]["pairs"] if row["prediction_id"] in ids],
        event_outcomes=events)


def write_predictions(out, rows):
    rows.sort(key=lambda r: r["video_id"])
    write(out / "predictions_by_video.json", rows)
    with (out / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for row in rows:
            for event in row["events"]:
                stream.write(json.dumps(dict(event, video_id=row["video_id"]), allow_nan=False) + "\n")


def run(args, status, log):
    out = args.output
    allowed, videos, folds, priors, config, select, digests = load_fixed_inputs()
    variants = load_variants(args.variants, allowed)
    if args.variants:
        status["variant_input_sha256"] = sha(args.variants)
    sys.path.insert(0, str(h.RUNTIME))
    import torch
    from participant.dense_context_v001.union_runtime import Runtime as DenseUnion
    from participant.masked_gap_v001.runtime import Runtime as MaskedGap

    torch.set_num_threads(1)
    observations = h.grouped_jsonl(h.RESERVOIR / "runtime/observations.jsonl", allowed)
    anchors = h.grouped_jsonl(h.RESERVOIR / "runtime/candidates.jsonl", allowed)
    union = {r["video_id"]: r["union"] for r in
             (json.loads(line) for line in h.UNION.read_text(encoding="utf-8").splitlines())}
    gap = {r["video_id"]: r["events"] for r in read(h.MASKED / "predictions_by_video.json")}
    final = {r["video_id"]: r["events"] for r in read(TABLE_REF / "predictions_by_video.json")}
    require(set(observations) == set(union) == set(gap) == set(final) == allowed,
            "Frozen reference video scope differs")
    baseline, runs, identity = [], [], []
    for fold in folds:
        fold_id = fold["fold_id"]
        vids = sorted(vid for vid in fold["held_out_video_ids"] if not variants or vid in variants)
        if not vids:
            continue
        paths = h.fold_weights(fold_id)
        dense_model, gap_model = DenseUnion(*paths[:4]), MaskedGap(paths[4])
        for vid in vids:
            video, original = videos[vid], observations[vid]
            control = replay(video, original, dense_model, gap_model, priors[vid], config, select, out)
            require(control["p1_candidates"] == anchors.get(vid, []), f"{vid}: P1 candidates differ")
            for key, reference in (("union_events", union), ("gap_events", gap), ("events", final)):
                require(h.event_identity(control[key]) == h.event_identity(reference[vid]),
                        f"{vid}: {key} candidate ID/frame/PTS/XY differs")
            baseline.append(dict(video_id=vid, events=control["events"]))
            identity.append(dict(video_id=vid, fold_id=fold_id, source=fold["held_out_family"],
                p1_count=len(control["p1_candidates"]), pool_count=len(control["candidates"]),
                union_count=len(control["union_events"]), gap_count=len(control["gap_events"]),
                table_count=len(control["events"])))
            write(out / "control" / (vid + ".json"), control)
            for variant in variants.get(vid, []):
                name = variant["variant_id"]
                inputs, changes = replace_observations(video, original, variant["edits"])
                folder = out / "variants" / name
                changed = any(r["before"] != r["after"] for r in changes)
                case = replay(video, inputs, dense_model, gap_model, priors[vid], config, select, out) if changed else control
                write(folder / "stage.json", case)
                write(folder / "observations_edits.json", dict(variant_id=name, video_id=vid, changes=changes,
                    changed_count=sum(r["before"] != r["after"] for r in changes)))
                write(folder / "stage_differences.json", compare_stages(control, case))
                runs.append((name, vid, case["events"], folder))
        log(dict(completed_fold=fold_id, control_videos=len(baseline), variants=len(runs)))

    write_predictions(out, baseline)
    write(out / "replay_identity.json", dict(videos=identity, p1_candidate_records_exact=True,
          union_gap_table_candidate_id_frame_pts_xy_exact=True, full_development121=len(identity) == 121))
    write(out / "prediction_seal.json", dict(
        inputs=digests, control_sha256=sha(out / "predictions_by_video.json"),
        variant_stage_sha256={name: sha(folder / "stage.json") for name, _, _, folder in runs},
        variant_input_sha256=status.get("variant_input_sha256")))
    scorer = h.load_module("trajectory_fixed_temporal_evaluator", h.SCORER)
    timeline = read(h.RESERVOIR / "training/timeline.json")
    require(set(scorer.validate_timeline(timeline)) == allowed, "Timeline scope differs")
    # For the subset command, untouched clips come from the sealed exact reference.
    baseline_by_video = final | {r["video_id"]: r["events"] for r in baseline}
    control_score = h.score_predictions(scorer, timeline,
        [dict(video_id=vid, events=events) for vid, events in baseline_by_video.items()])
    reference_score = read(TABLE_REF / "strict.json")
    metrics = control_score["metrics_on_evaluable_regions"]
    require(tuple(metrics[k] for k in ("tp", "fp", "fn")) == (593, 116, 87) and
            metrics == reference_score["metrics_on_evaluable_regions"] and
            control_score["eligible_positive_events"] == 680 and
            all(control_score[k] == reference_score[k] for k in (
                "total_predictions", "unknown_excluded_predictions", "partial_positive_excluded_predictions",
                "per_clip", "matching", "missed_event_ids")),
            f"Strict control differs from the frozen score: {metrics}, total={control_score['total_predictions']}")
    write(out / "strict.json", control_score)
    for name, vid, events, folder in runs:
        rows = [dict(video_id=other, events=events if other == vid else baseline_by_video[other])
                for other in baseline_by_video]
        result = h.score_predictions(scorer, timeline, rows)
        write(folder / "strict.json", dict(variant_id=name, video_id=vid, tolerance_seconds=0.0,
            control=video_scores(control_score, vid), variant=video_scores(result, vid),
            development121_with_only_this_variant=result["metrics_on_evaluable_regions"]))
    status.update(completed=True, exit_code=0, control_videos=len(baseline), variants=len(runs),
                  control_metrics=metrics, cached_cpu_only=True)
    log(dict(completed=True, control_videos=len(baseline), variants=len(runs), control_metrics=metrics))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", type=Path, help="JSON object with an optional edit list per variant")
    args = parser.parse_args()
    args.output = args.output.resolve()
    require(args.output.parent == EXP / "runs" and args.output.name.startswith("replay_"),
            "Use a new runs/replay_* directory under this experiment")
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv,
                  python=sys.executable, completed=False, exit_code=1, training_runs=0,
                  media_decodes=0, image_model_forwards=0, ssh_connections=0, protected33_used=False)
    write(args.output / "run_status.json", status)

    def log(value):
        line = json.dumps(value, ensure_ascii=False, allow_nan=False)
        print(line, flush=True)
        with (args.output / "console.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    try:
        run(args, status, log)
    except Exception:
        status["error"] = traceback.format_exc()
        log(dict(error=status["error"]))
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-start)
        write(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
