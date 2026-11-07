"""One predeclared 121-video channel-fallback replay; no visual forward or fit.

Prepare seals input/source hashes. Run rebuilds both arms from detector observations,
seals predictions, then applies the existing development temporal evaluator once.
The ch0 lookahead is available at EOF; P1 replay availability is not live latency.
"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RUNTIME = ROOT / "experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang"
SELECTOR = EXP / "versions/v001/participant/pingpang/participant/ball_channel_fallback_v001/selector.py"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
PROBE = ROOT / "experiments/20261107_pose_gap_runtime/runs/server_full_runtime_v001/collection_20261107T130024049993Z/extracted/runs/runtime_and_channels_v001/ball_channels"
MASKED = ROOT / "experiments/20261107_masked_gap_decision/runs/lofo_v001"
UNION = ROOT / "experiments/20261105_coverage_aware_events/runs/combined_runtime_v001/predictions.jsonl"
ALLOW = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
PROTOCOL = EXP / "analysis/channel_fallback_protocol_v001.json"
RUN = EXP / "runs/channel_fallback_replay_v001"
REPORT = EXP / "analysis/channel_fallback_result_v001.json"


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def relative(path):
    return path.relative_to(ROOT).as_posix()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fold_weights(fold):
    dense = ROOT / f"experiments/20261105_coverage_aware_events/runs/lofo_v001/folds/{fold:02d}"
    window = ROOT / f"experiments/20261104_event_presence_location/runs/lofo_v001/folds/{fold:02d}"
    return [dense / "model.pt", dense / "normalization.json", window / "model.pt",
            window / "normalization.json", MASKED / f"weights/fold_{fold:02d}.json"]


def prepare():
    if PROTOCOL.exists():
        raise FileExistsError("Protocol already frozen; do not overwrite")
    files = [ALLOW, SELECTOR, Path(__file__), SCORER, UNION,
             RESERVOIR / "runtime/videos.json", RESERVOIR / "runtime/observations.jsonl",
             RESERVOIR / "runtime/candidates.jsonl", RESERVOIR / "splits/lofo_by_video.json",
             RESERVOIR / "training/timeline.json", PROBE / "native_frame_channels.jsonl",
             PROBE / "summary.json", PROBE / "run_status.json",
             MASKED / "predictions_by_video.json", MASKED / "strict.json"]
    for fold in range(10):
        files.extend(fold_weights(fold))
    files.extend(sorted(RUNTIME.rglob("*.py")))
    write(PROTOCOL, dict(schema="channel_fallback_protocol.v1", frozen_utc=datetime.now(timezone.utc).isoformat(),
        question="Does one same-native-frame fallback improve the complete frozen LOFO event chain?",
        strategy=dict(preserve_original_ch1_if_confidence_at_least=.75,
            alternate_channels=[0, 2], alternate_minimum_peak=.75,
            alternate_selection="highest peak, exact tie chooses channel 0",
            no_qualified_alternate="retain original ch1 including low confidence or None",
            padding="preserve original input row 0", final_native_frame="exclude; no original ch1 row",
            detection_fields=["x", "y", "conf"], real_native_support="0 through frame_count-2",
            smoothing=False, mean_heatmap=False, threshold_sweep=False, source_specific_rules=False),
        scope=dict(videos=121, sources=10, public15=False, protected33=False,
            new_training_runs=0, visual_model_forwards=0, media_decodes=0,
            two_arms=["original_ch1", "fixed_channel_fallback"],
            models="same 10 source-held-out dense/window/gap weights for both arms",
            recompute="P1 precooldown, E03, localization support, dense candidate pool, both expert features/forward/selection, gap proposals/features/classifier/admission",
            boundary="EOF cached-visual-observation capability experiment; no native XY truth, hidden score, accuracy of detections, live release equivalence or complete FPS claim"),
        evaluation=dict(predictions_sealed_before_new_timeline_read=True,
            known_reference="Existing MASKED_GAP development score 593/151/87; its file format was inspected before this run, not used to change the fixed strategy",
            primary="same frozen strict temporal evaluator, tolerance zero", secondary="source and matched-event differences",
            comparison="Replay control must reproduce prior output frame/PTS/XY/candidate IDs and original P1 anchors",
            decision="Assess complete net TP/FP/FN, per-source balance and replacement mechanism; no automatic adoption from added reliable observations"),
        limitations=["Different temporal heads have uncalibrated peaks; largest peak may be wrong.",
            "ch0 for native n comes from input n+2; EOF permits this but original P1 diagnostic availability is synthetic replay availability, not real online arrival.",
            "Fixed LOFO models were trained on original observations; changed input distribution can harm downstream classification.",
            "121 is repeatedly used development data; source-held-out predictions are not independent final testing."],
        input_source_sha256={relative(p):sha(p) for p in sorted(set(files))}))
    print(json.dumps(dict(protocol=relative(PROTOCOL), sha256=sha(PROTOCOL), files=len(set(files)))))


def check_selector():
    select = load_module("channel_fallback_selector_checks", SELECTOR).replace_observations
    points = [dict(x=10., y=20., conf=.8), dict(x=11., y=21., conf=.72), None, None]
    video = dict(clip_id="fixture", frame_count=5)
    obs = [dict(input_frame=0, native_frame=None, native_pts_seconds=None, center_is_padding=True, detection=None)]
    native = []
    for frame, point in enumerate(points):
        obs.append(dict(input_frame=frame+1, native_frame=frame, native_pts_seconds=frame*.04,
                        center_is_padding=False, detection=point))
        alternates = [{"x":30., "y":40., "conf":.9}, {"x":50., "y":60., "conf":.9}]
        if frame == 2:
            alternates[1]["conf"] = .95
        if frame == 3:
            alternates = [None, None]
        native.append(dict(native_frame=frame, native_pts_seconds=frame*.04,
            samples=[dict(channel=0, all_pixel=alternates[0]), dict(channel=1, all_pixel=point),
                     dict(channel=2, all_pixel=alternates[1])]))
    native.append(dict(native_frame=4, native_pts_seconds=.16,
                       samples=[dict(channel=2, all_pixel=dict(x=99.,y=99.,conf=.99))]))
    result, receipt = select(video, obs, native)
    assert result[0] == obs[0] and result[1] == obs[1]
    assert result[2]["detection"]["x"] == 30.  # exact peak tie goes to ch0
    assert result[3]["detection"]["x"] == 50.  # greater peak goes to ch2
    assert result[4] == obs[4] and len(result) == len(obs)
    assert receipt["replaced"] == 2 and receipt["reliable_originals_preserved"] == 1
    write(EXP / "analysis/channel_fallback_checks_v001.json", dict(completed=True,
        checked_utc=datetime.now(timezone.utc).isoformat(), selector_sha256=sha(SELECTOR),
        checks=["reliable ch1 fields preserved", "exact tie to ch0 and maximum peak to ch2",
                "no qualified alternate preserves original", "padding and original tail range preserved"],
        checks_passed=4, data_videos_read=0, model_forwards=0))
    print("selector: reliable preservation, tie/highest, no alternate, padding/tail passed")


def grouped_jsonl(path, allowed):
    result = defaultdict(list)
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["video_id"] not in allowed:
                raise ValueError("Input contains video outside development121")
            result[row["video_id"]].append(row)
    return result


def event_identity(events):
    return [(r["candidate_id"], r["frame_id"], r["pts_seconds"], r["x"], r["y"]) for r in events]


def replay_capture(video, observations, output):
    from core.types import RunContext, VideoMeta
    from participant.event_expert_fusion_v001 import solution as module

    class CachedDetector:
        def reset(self):
            self.position = 0

        def detect(self, image, width, height):
            row = observations[self.position]
            assert row["input_frame"] == self.position
            self.position += 1
            return row["detection"]

    owner = module.Solution()
    owner.context = RunContext(input_dir="unused-existing-cache", output_dir=str(output), decoder="cached")
    owner.det = module.DetectorObserver(CachedDetector(), owner)
    meta = VideoMeta(video_id=video["clip_id"], path=video["path"], angle="cached", fps=0,
                    width=video["width"], height=video["height"], n_frames=video["frame_count"])
    owner.reset(meta)
    for fid, pts in enumerate(video["pts_seconds"]):
        assert owner.process_frame(None, dict(video_id=video["clip_id"], frame_id=fid, pts=pts,
            width=video["width"], height=video["height"])) == []
    result = owner.finish_capture(meta)
    assert owner.observations == observations
    return result


def score_predictions(scorer, timeline, rows):
    predictions = []
    for row in sorted(rows, key=lambda x:x["video_id"]):
        for event in row["events"]:
            predictions.append(dict(**{k:v for k,v in event.items() if k not in ("clip_id", "native_frame_id")},
                clip_id=row["video_id"], native_frame_id=event["frame_id"]))
    return scorer.evaluate(timeline, predictions, 0.0)


def outcome_difference(control, candidate):
    matched_control = {r["event_id"] for r in control["matching"]["pairs"]}
    matched_candidate = {r["event_id"] for r in candidate["matching"]["pairs"]}
    key = lambda r:(r["clip_id"], r["candidate_id"], r["native_frame_id"], r["x"], r["y"])
    control_fp = {key(r):r for r in control["event_outcomes"] if r["assessment"] == "fp_in_evaluable_range"}
    candidate_fp = {key(r):r for r in candidate["event_outcomes"] if r["assessment"] == "fp_in_evaluable_range"}
    return dict(recovered_event_ids=sorted(matched_candidate-matched_control),
        lost_event_ids=sorted(matched_control-matched_candidate),
        common_matched_events=len(matched_control & matched_candidate),
        new_fp_predictions=[candidate_fp[k] for k in sorted(candidate_fp.keys()-control_fp.keys())],
        removed_fp_predictions=[control_fp[k] for k in sorted(control_fp.keys()-candidate_fp.keys())],
        matching_identity_warning="Matched event IDs may be ambiguous where intervals overlap; aggregate maximum matching TP/FP/FN is the primary comparison.")


def run():
    started = time.perf_counter()
    protocol = read(PROTOCOL)
    for path, expected in protocol["input_source_sha256"].items():
        if sha(ROOT / path) != expected:
            raise ValueError("Frozen file changed: " + path)
    RUN.mkdir(parents=True, exist_ok=False)
    write(RUN / "run_status.json", dict(state="running", started_utc=datetime.now(timezone.utc).isoformat(),
                                      protocol_sha256=sha(PROTOCOL)))
    try:
        sys.path.insert(0, str(RUNTIME))
        import torch
        torch.set_num_threads(1)
        from participant.dense_context_v001.union_runtime import Runtime as DenseUnion
        from participant.masked_gap_v001.runtime import Runtime as MaskedGap
        select = load_module("channel_fallback_selector_run", SELECTOR).replace_observations
        allowed = set(read(ALLOW)["video_ids"])
        videos = {v["clip_id"]:v for v in read(RESERVOIR / "runtime/videos.json")["clips"]}
        assert len(allowed) == 121 and set(videos) == allowed
        observations = grouped_jsonl(RESERVOIR / "runtime/observations.jsonl", allowed)
        channels = grouped_jsonl(PROBE / "native_frame_channels.jsonl", allowed)
        originals = grouped_jsonl(RESERVOIR / "runtime/candidates.jsonl", allowed)
        union_reference = {r["video_id"]:r["union"] for r in
            (json.loads(line) for line in UNION.read_text(encoding="utf-8").splitlines())}
        masked_reference = {r["video_id"]:r["events"] for r in read(MASKED / "predictions_by_video.json")}
        folds = read(RESERVOIR / "splits/lofo_by_video.json")["folds"]
        assert set(v for f in folds for v in f["held_out_video_ids"]) == allowed
        predictions = dict(original_ch1=[], fixed_channel_fallback=[])
        replacements, diagnostics = [], []
        identity = dict(original_ch1_exact=True, original_p1_candidates_exact=True,
            original_dense_union_frame_pts_xy_ids_exact=True, original_masked_gap_frame_pts_xy_ids_exact=True)
        for fold in folds:
            foldid = fold["fold_id"]
            paths = fold_weights(foldid)
            base = DenseUnion(*paths[:4])
            gap = MaskedGap(paths[4])
            for vid in sorted(fold["held_out_video_ids"]):
                video = videos[vid]
                new_observations, receipt = select(video, observations[vid], channels[vid])
                replacements.append(receipt)
                for arm, inputs in (("original_ch1", observations[vid]), ("fixed_channel_fallback", new_observations)):
                    anchors = replay_capture(video, inputs, RUN / arm)
                    if arm == "original_ch1":
                        assert anchors == originals[vid], (vid, "P1 anchor identity")
                    result = base.predict(video, inputs, anchors)
                    addition = gap.apply(video, inputs, result["events"])
                    if arm == "original_ch1":
                        assert event_identity(result["events"]) == event_identity(union_reference[vid]), (vid,"dense union identity")
                        assert event_identity(addition["events"]) == event_identity(masked_reference[vid]), (vid,"masked gap identity")
                    predictions[arm].append(dict(video_id=vid, events=addition["events"]))
                    output = RUN / arm / vid
                    write(output / "p1_precooldown.json", anchors)
                    write(output / "candidate_pool.json", result["candidates"])
                    write(output / "expert_events.json", dict(dense=result["dense_events"], window=result["window_events"], union=result["events"]))
                    write(output / "gap_receipt.json", addition["receipt"])
                    diagnostics.append(dict(video_id=vid, arm=arm, fold=foldid, source=fold["held_out_family"],
                        p1_precooldown_count=len(anchors), full_candidate_count=len(result["candidates"]),
                        dense_event_count=len(result["dense_events"]), window_event_count=len(result["window_events"]),
                        union_event_count=len(result["events"]), masked_gap_added=addition["receipt"]["added_event_count"],
                        final_event_count=len(addition["events"]), build_inputs_calls=result["build_inputs_calls"],
                        gap_proposals=len(addition["receipt"]["proposals"]),
                        cpu_cached_decision_seconds=result["decision_seconds"] + addition["receipt"]["timing_seconds"]["gap_total"]))
            print(json.dumps(dict(completed_fold=foldid, source=fold["held_out_family"],
                completed_videos=len(predictions["original_ch1"])), ensure_ascii=False), flush=True)
        sealed = {}
        for arm, rows in predictions.items():
            rows.sort(key=lambda r:r["video_id"])
            path = RUN / arm / "predictions_by_video.json"
            write(path, rows)
            sealed[relative(path)] = sha(path)
        write(RUN / "replacements.json", replacements)
        write(RUN / "diagnostics.json", diagnostics)
        write(RUN / "prediction_seal.json", dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
            predictions_sha256=sealed, timeline_read_for_this_run=False, control_identity=identity))
        # No new timeline read occurs before both automatically generated arms are sealed.
        timeline = read(RESERVOIR / "training/timeline.json")
        scorer = load_module("channel_fixed_timeline_evaluator", SCORER)
        control = read(MASKED / "strict.json")
        candidate = score_predictions(scorer, timeline, predictions["fixed_channel_fallback"])
        assert candidate["eligible_positive_events"] == 680
        write(RUN / "fixed_channel_fallback/strict.json", candidate)
        difference = outcome_difference(control, candidate)
        write(RUN / "event_differences.json", difference)
        source_control = {r["camera_family"]:r for r in control["per_camera_family"]}
        source_diff = []
        receipt_by_video = {r["video_id"]:r for r in replacements}
        for row in candidate["per_camera_family"]:
            old = source_control[row["camera_family"]]
            source_diff.append(dict(source=row["camera_family"], replaced_observations=sum(receipt_by_video[v]["replaced"] for v in row["clips"]),
                control={k:old[k] for k in ("tp","fp","fn","f1")}, candidate={k:row[k] for k in ("tp","fp","fn","f1")},
                delta={k:row[k]-old[k] for k in ("tp","fp","fn","f1")}))
        totals = {}
        for arm in predictions:
            ds = [r for r in diagnostics if r["arm"] == arm]
            totals[arm] = {k:sum(r[k] for r in ds) for k in ("p1_precooldown_count","full_candidate_count","dense_event_count",
                "window_event_count","union_event_count","masked_gap_added","final_event_count","gap_proposals","build_inputs_calls")}
        report = dict(schema="channel_fallback_result.v1", completed=True, exit_code=0,
            completed_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=sha(PROTOCOL),
            input_source_sha256=protocol["input_source_sha256"], prediction_seal=read(RUN / "prediction_seal.json"),
            scope=protocol["scope"], identity=identity, source_groups=10,
            observation_counts=dict(replaced=sum(r["replaced"] for r in replacements),
                reliable_originals_preserved=sum(r["reliable_originals_preserved"] for r in replacements),
                unchanged_unreliable=sum(r["unchanged_unreliable"] for r in replacements),
                padding_preserved=sum(r["padding_records_preserved"] for r in replacements),
                newly_detected_from_none=sum(c["old"] is None for r in replacements for c in r["changes"]),
                selected_sources={str(c):sum(r["selected_sources"][str(c)] for r in replacements) for c in (0,2)},
                added_rows=0, excluded_tail_frames=121),
            chain_totals=totals,
            control_metrics=control["metrics_on_evaluable_regions"],
            candidate_metrics=candidate["metrics_on_evaluable_regions"],
            delta_metrics={k:candidate["metrics_on_evaluable_regions"][k]-control["metrics_on_evaluable_regions"][k]
                           for k in ("tp","fp","fn","precision","recall","f1")},
            excluded_predictions=dict(control=control["unknown_excluded_predictions"],candidate=candidate["unknown_excluded_predictions"]),
            source_differences=source_diff,
            event_differences=dict(recovered_event_ids=difference["recovered_event_ids"],lost_event_ids=difference["lost_event_ids"],
                new_fp_count=len(difference["new_fp_predictions"]),removed_fp_count=len(difference["removed_fp_predictions"]),
                detail=relative(RUN / "event_differences.json")),
            execution=dict(cpu_threads=1, cached_video_arms=242, distinct_frozen_event_models=30,
                dense_predict_calls=242, window_score_calls=242, gap_apply_calls=242,
                new_training_runs=0, visual_model_forwards=0, media_decodes=0, gpu_jobs=0, ssh_connections=0,
                new_timeline_scoring_calls=1, control_score_reused_after_exact_output_check=True,
                wall_seconds=time.perf_counter()-started),
            limitations=protocol["limitations"] + ["Temporal strict score is not ball-coordinate accuracy or official XY/time score.",
                "Cached replay duration excludes video decode and official visual inference; it is not complete FPS."])
        write(REPORT, report)
        write(RUN / "run_status.json", dict(state="completed", exit_code=0, report=relative(REPORT),
            completed_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started))
        (RUN / "exit_code.txt").write_text("0\n", encoding="utf-8")
        print(json.dumps(dict(control=report["control_metrics"], candidate=report["candidate_metrics"],
                              observations=report["observation_counts"])), flush=True)
    except Exception:
        failure = traceback.format_exc()
        (RUN / "failure.txt").write_text(failure, encoding="utf-8")
        write(RUN / "run_status.json", dict(state="failed", exit_code=1, error=failure))
        (RUN / "exit_code.txt").write_text("1\n", encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "prepare", "run"))
    args = parser.parse_args()
    {"check":check_selector, "prepare":prepare, "run":run}[args.mode]()
