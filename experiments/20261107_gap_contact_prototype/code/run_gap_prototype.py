"""One frozen development121 gap proposal and fixed-admission cache experiment."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DATA = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
DENSE = ROOT / "experiments/20261105_coverage_aware_events"
PLAN = EXP / "protocol_v001.json"
MODULE = EXP / "versions/v001/participant/pingpang/participant/gap_contact_v001/proposal.py"
PATHS = dict(
    policy=ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
    videos=DATA / "runtime/videos.json", observations=DATA / "runtime/observations.jsonl",
    timeline=DATA / "training/timeline.json", branches=DENSE / "runs/combined_runtime_v001/predictions.jsonl",
    baseline=DENSE / "runs/lofo_v001/evaluation/window_dense_union/strict.json",
    subsets=DENSE / "analysis/coverage_diagnosis_v001.json",
    build_seal=DENSE / "runs/dataset_v001/build_plan.json",
    prior_seal=ROOT / "experiments/20261106_streaming_3d_restore/runs/cached_fusion_v002/input_seal.json",
    scorer=ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py")


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def runtime_inputs():
    allowed = set(read(PATHS["policy"])["video_ids"])
    videos = {v["clip_id"]: v for v in read(PATHS["videos"])["clips"]}
    observations = defaultdict(list)
    for row in lines(PATHS["observations"]):
        assert row["video_id"] in allowed
        observations[row["video_id"]].append(row)
    assert len(allowed) == 121 and set(videos) == set(observations) == allowed
    for vid, video in videos.items():
        pts = video["pts_seconds"]
        assert len(pts) == video["frame_count"] and all(a < b for a, b in zip(pts, pts[1:]))
        frames = []
        for row in observations[vid]:
            assert (row["width"], row["height"]) == (video["width"], video["height"])
            if not row["center_is_padding"]:
                frame = row["native_frame"]
                assert isinstance(frame, int) and 0 <= frame < len(pts)
                assert abs(row["native_pts_seconds"] - pts[frame]) <= 1e-9
                frames.append(frame)
        assert len(frames) == len(set(frames)), "Duplicate physical center observation"
    return allowed, videos, observations


def prepare():
    allowed, videos, observations = runtime_inputs()
    prior = read(PATHS["prior_seal"])["inputs"]
    built = read(PATHS["build_seal"])["input_sha256"]
    for key in ("videos", "timeline", "branches", "baseline", "scorer"):
        assert sha(PATHS[key]) == prior[PATHS[key].relative_to(ROOT).as_posix()]
    for key in ("policy", "observations"):
        assert sha(PATHS[key]) == built[PATHS[key].relative_to(ROOT).as_posix()]
    module = load("gap_proposal_prepare", MODULE)
    protocol = dict(schema="automatic_gap_contact_prototype.v1", prepared_utc=datetime.now(timezone.utc).isoformat(),
        video_ids=sorted(allowed), videos=121, config=module.CONFIG,
        admission=dict(minimum_seconds=0.08, priority="Preserve all original 2D; new proposals sorted by -score, PTS, frame",
                       no_new_classifier=True, no_threshold_search=True),
        generation_inputs=["runtime/videos.json metadata", "runtime/observations.jsonl"],
        labels_loaded_after_proposals_saved=True,
        input_sha256={key: sha(path) for key, path in PATHS.items()},
        source_sha256={str(path.relative_to(ROOT).as_posix()): sha(path) for path in (MODULE, Path(__file__), PATHS["scorer"])},
        development_observations=sum(map(len, observations.values())),
        references=["https://arxiv.org/html/2504.10035v1", "https://arxiv.org/html/2511.20250v1"],
        method_record="实验记录.md: 方法依据与事前方案; the text was written before candidate generation",
        evaluation=dict(tolerance_seconds=0.0, new_full_scoring_runs=1, baseline="reuse sealed strict result",
                        coordinate_metric=None, candidate_coverage_is_not_detection_score=True),
        operations=dict(training_runs=0, pretrained_model_forwards=0, full_video_inference_runs=0,
                        public15_used=False, protected33_used=False, ssh=False))
    save(PLAN, protocol)
    print(json.dumps(dict(prepared=True, protocol_sha256=sha(PLAN), videos=len(videos))))


def identity(rows):
    return sorted((r.get("clip_id", r.get("video_id")), r.get("native_frame_id", r.get("frame_id")),
                   r["pts_seconds"], r["x"], r["y"]) for r in rows)


def compact(result):
    groups = result["per_camera_family"]
    return dict(metrics=result["metrics_on_evaluable_regions"], per_source=groups,
                macro_f1=sum(g["f1"] for g in groups) / len(groups))


def execute(out):
    plan = read(PLAN)
    assert all(sha(PATHS[key]) == value for key, value in plan["input_sha256"].items())
    assert all(sha(ROOT / key) == value for key, value in plan["source_sha256"].items())
    module = load("gap_proposal_execute", MODULE)
    assert module.CONFIG == plan["config"]
    allowed, videos, observations = runtime_inputs()
    assert sorted(allowed) == plan["video_ids"]
    generation_start = time.perf_counter()
    proposals = []
    with (out / "proposals.jsonl").open("x", encoding="utf-8") as stream:
        for vid in sorted(allowed):
            result = module.propose(videos[vid], observations[vid])
            assert result["video_id"] == vid and result["config"] == plan["config"]
            for candidate in result["candidates"]:
                f = candidate["frame_id"]
                assert candidate["pts_seconds"] == videos[vid]["pts_seconds"][f]
                assert 0 <= candidate["x"] < videos[vid]["width"] and 0 <= candidate["y"] < videos[vid]["height"]
            proposals.append(result)
            stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
    generation_seconds = time.perf_counter() - generation_start
    save(out / "proposal_seal.json", dict(sha256=sha(out / "proposals.jsonl"), videos=121,
        candidates=sum(len(p["candidates"]) for p in proposals), generation_seconds=generation_seconds,
        labels_or_baseline_loaded_during_generation=False, config=plan["config"]))

    # Label-dependent evaluation begins only after every automatic proposal is sealed.
    timeline, baseline, subsets = read(PATHS["timeline"]), read(PATHS["baseline"]), read(PATHS["subsets"])
    scorer = load("frozen_gap_timeline", PATHS["scorer"])
    clips = scorer.validate_timeline(timeline)
    assert set(clips) == allowed and all(videos[v]["pts_seconds"] == clips[v]["pts_seconds"] for v in allowed)
    assert all(row["video_id"] in allowed for row in subsets["event_details"])
    branches = {row["video_id"]: row for row in lines(PATHS["branches"])}
    assert set(branches) == allowed
    old_rows = [dict(**{k: value for k, value in event.items() if k not in {"clip_id", "native_frame_id"}},
                     clip_id=vid, native_frame_id=event["frame_id"])
                for vid in sorted(allowed) for event in branches[vid]["union"]]
    assert identity(old_rows) == identity(baseline["event_outcomes"]), "Baseline frame/PTS/XY differs"
    assert baseline["metrics_on_evaluable_regions"]["tp"] == 580
    predictions, video_outputs, admission, raw_rows = [], [], [], []
    for proposal in proposals:
        vid = proposal["video_id"]
        current = [dict(event) for event in branches[vid]["union"]]
        accepted, excluded = [], []
        for event in sorted(proposal["candidates"], key=lambda c: (-c["score"], c["pts_seconds"], c["frame_id"])):
            raw_rows.append(dict(event, clip_id=vid, native_frame_id=event["frame_id"]))
            conflicts = [e["candidate_id"] for e in current if abs(e["pts_seconds"] - event["pts_seconds"]) < 0.08]
            if conflicts:
                excluded.append(dict(candidate_id=event["candidate_id"], reason="minimum_interval_conflict", conflicts=conflicts))
            else:
                accepted.append(event["candidate_id"])
                current.append(dict(event, selected_model="gap_contact_prototype"))
        current.sort(key=lambda c: (c["pts_seconds"], c["frame_id"]))
        video_outputs.append(dict(video_id=vid, events=current))
        predictions.extend(dict(**{k: value for k, value in event.items() if k not in {"clip_id", "native_frame_id"}},
                                clip_id=vid, native_frame_id=event["frame_id"]) for event in current)
        admission.append(dict(video_id=vid, proposed=len(proposal["candidates"]), accepted_ids=accepted, excluded=excluded))
    assert len({r["candidate_id"] for r in raw_rows}) == len(raw_rows)
    save(out / "predictions_by_video.json", video_outputs)
    save(out / "predictions.json", predictions)
    save(out / "admission.json", admission)
    result = scorer.evaluate(timeline, predictions, 0.0)
    assert result["eligible_positive_events"] == 680
    save(out / "strict.json", result)

    old_hits = {p["event_id"] for p in baseline["matching"]["pairs"]}
    new_hits = {p["event_id"] for p in result["matching"]["pairs"]}
    eligible = [{**e, "clip_id": vid} for vid, c in clips.items() for e in c["events"]
                if e["event_id"] in set(result["matching"]["adjacency"])]
    raw_valid = scorer.validate_events(raw_rows, clips)
    raw_match = scorer.max_matching(eligible, [r for r in raw_valid if clips[r["clip_id"]]["states"][r["native_frame_id"]] == "evaluable"], 0.0)
    raw_hits = {p["event_id"] for p in raw_match["pairs"]}
    raw_ids = {r["candidate_id"] for r in raw_rows}
    new_outcomes = [r for r in result["event_outcomes"] if r["candidate_id"] in raw_ids]
    classifications = []
    for row in new_outcomes:
        c = clips[row["clip_id"]]
        overlaps = [e for e in c["events"] if e["pts_interval_seconds"][0] - 1e-9 <= row["pts_seconds"] <= e["pts_interval_seconds"][1] + 1e-9]
        if row["assessment"] == "tp": kind = "matched_table_contact"
        elif "excluded" in row["assessment"]: kind = row["assessment"]
        elif any(e["event_id"] in result["matching"]["adjacency"] for e in overlaps): kind = "duplicate_table_interval"
        elif any(e["kind"] == "racket_hit" for e in overlaps): kind = "labeled_racket_hit_interval"
        else: kind = "other_evaluable_background"
        classifications.append(dict(candidate_id=row["candidate_id"], video_id=row["clip_id"], frame_id=row["native_frame_id"],
            kind=kind, assessment=row["assessment"], overlapping_event_ids=[e["event_id"] for e in overlaps],
            overlapping_kinds=sorted({e["kind"] for e in overlaps}), coordinate_status="inferred_xy_not_independently_scored"))
    group_results = {}
    for name, expected in (("no_candidate28", 28), ("no_positive_window133", 133)):
        ids = {e["event_id"] for e in subsets["event_details"] if name in e["target_groups"]}
        assert len(ids) == expected
        group_results[name] = dict(events=expected, baseline_hits=len(old_hits & ids), final_hits=len(new_hits & ids),
            candidate_pool_hits=len(raw_hits & ids), recovered=sorted((new_hits - old_hits) & ids), lost=sorted((old_hits - new_hits) & ids))
    save(out / "new_candidate_classification.json", classifications)
    summary = dict(completed=True, protocol_sha256=sha(PLAN), input_sha256=plan["input_sha256"],
        proposal_sha256=sha(out / "proposals.jsonl"), predictions_sha256=sha(out / "predictions.json"),
        baseline=compact(baseline), prototype=compact(result), baseline_outputs_preserved=True,
        recovered_vs_2d=sorted(new_hits - old_hits), lost_vs_2d=sorted(old_hits - new_hits),
        match_assignment_may_be_ambiguous=result["matching"]["identity_assignment_may_be_ambiguous"],
        proposed=len(raw_rows), accepted=len(new_outcomes), suppressed=len(raw_rows) - len(new_outcomes),
        new_candidate_classification=dict(Counter(r["kind"] for r in classifications)),
        candidate_pool=dict(matched_table_events=len(raw_hits), new_vs_baseline=sorted(raw_hits - old_hits),
                            note="Proposal-only maximum-cardinality temporal coverage; not final detector precision/F1"),
        subsets=group_results, generation_seconds=generation_seconds,
        gap_counts={key: sum(p["counts"][key] for p in proposals) for key in ("reliable_observations", "gaps", "proposals")},
        gap_reasons=dict(sum((Counter(p["counts"]["reasons"]) for p in proposals), Counter())),
        scoring_runs=1, baseline_scoring_runs=0, **plan["operations"],
        limitations=["Repeated development121; not independent generalization",
                     "Gap fit proposes contacts and does not classify bounce versus racket hit",
                     "Temporal interval evaluation only; inferred XY has no independent coordinate acceptance",
                     "Existing predictions preserved; matched event identities can change through ambiguous reassignment",
                     "Cached CPU generation time is not full inference FPS"])
    save(out / "report.json", summary)
    save(EXP / "analysis" / (out.name + ".json"), summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run-name", default="gap_prototype_v001")
    args = parser.parse_args()
    if args.prepare:
        prepare()
        return
    if Path(args.run_name).name != args.run_name:
        raise ValueError("Expected simple run name")
    out = EXP / "runs" / args.run_name
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, pid=os.getpid(), completed=False, exit_code=1)
    with (out / "console.log").open("x", encoding="utf-8") as console:
        try:
            with redirect_stdout(console), redirect_stderr(console):
                report = execute(out)
                print(json.dumps(dict(proposed=report["proposed"], accepted=report["accepted"], metrics=report["prototype"]["metrics"])))
            status.update(completed=True, exit_code=0)
        except BaseException:
            status["error"] = traceback.format_exc()
            console.write(status["error"])
            raise
        finally:
            status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start)
            save(out / "run_status.json", status)
            (out / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="utf-8")
    print(json.dumps(dict(completed=True, run=args.run_name, metrics=report["prototype"]["metrics"], proposed=report["proposed"], accepted=report["accepted"])))


if __name__ == "__main__":
    main()
