"""One frozen development121 cache evaluation; no model, media or training.

Every spatial path is constructed only after membership in the current 121
allow-list is established.  Parent predictions and temporal-only evaluation
are existing source-held-out development evidence, not an independent test.
"""
from collections import Counter
import argparse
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
PARENT = ROOT / "experiments/20261105_coverage_aware_events"
SOURCE = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
SPATIAL = ROOT / "experiments/20261104_spatial_event_context/runs/server_spatial_v001/collection_20261104T122136070848Z/extracted/runs/spatial_v001/videos"
SCORER = ROOT / "experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py"
INNER = EXP / "versions/v001/participant/pingpang/participant"
sys.path.insert(0, str(INNER))
from streaming_3d_v001.fusion import fuse_result


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(row) for row in path.read_text(encoding="utf-8-sig").splitlines() if row.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_status(path, value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def identity(event):
    return (event["frame_id"],event["pts_seconds"],event["x"],event["y"])


def key(event):
    return event["clip_id"],event["native_frame_id"]


def compact(result):
    families = result["per_camera_family"]
    return dict(metrics=result["metrics_on_evaluable_regions"],total_predictions=result["total_predictions"],
        unknown_excluded_predictions=result["unknown_excluded_predictions"],
        partial_positive_excluded_predictions=result["partial_positive_excluded_predictions"],
        source_macro_f1=sum(row["f1"] for row in families)/len(families),per_camera_family=families)


def execute(output):
    paths = dict(protocol=EXP/"protocol_v001.json",
        allowed=ROOT/"experiments/20261102_research_foundation/data/development_videos.json",
        branches=PARENT/"runs/combined_runtime_v001/predictions.jsonl",
        branch_receipt=PARENT/"analysis/combined_runtime_v002.json",
        parent_strict=PARENT/"runs/lofo_v001/evaluation/window_dense_union/strict.json",
        parent_predictions=PARENT/"runs/lofo_v001/evaluation/window_dense_union/predictions.json",
        parent_report=PARENT/"runs/lofo_v001/report.json",
        index=PARENT/"runs/dataset_v001/index.jsonl",
        videos=SOURCE/"runtime/videos.json",timeline=SOURCE/"training/timeline.json",scorer=SCORER)
    protocol = read(paths["protocol"])
    assert protocol["data_policy"]["new_training_runs"] == 0
    assert protocol["event_policy"]["minimum_separation_seconds"] == .08
    allowed = set(read(paths["allowed"])["video_ids"])
    assert len(allowed) == 121
    videos = {row["clip_id"]:row for row in read(paths["videos"])["clips"]}
    timeline = read(paths["timeline"])
    assert set(videos) == {row["clip_id"] for row in timeline["clips"]} == allowed
    branch_rows = lines(paths["branches"])
    assert len(branch_rows) == 121
    branches = {row["video_id"]:row for row in branch_rows}
    assert set(branches) == allowed
    receipt = read(paths["branch_receipt"])
    assert receipt["passed"] and receipt["predictions_sha256"] == sha(paths["branches"])
    assert receipt["metadata_comparison_correction"]["original_predictions_sha256"] == sha(paths["branches"])
    assert all(receipt["selected_frame_pts_xy_exact"].values())
    index = lines(paths["index"])
    assert all(row["video_id"] in allowed for row in index)
    indexed = {vid:{} for vid in allowed}
    for row in index:
        assert row["native_frame"] not in indexed[row["video_id"]]
        indexed[row["video_id"]][row["native_frame"]] = row
    expected = {vid:[] for vid in allowed}
    for row in read(paths["parent_predictions"]):
        assert row["clip_id"] in allowed
        expected[row["clip_id"]].append(row)
    before = read(paths["parent_strict"])
    assert all(row["clip_id"] in allowed for row in before["event_outcomes"])
    parent_report = read(paths["parent_report"])["evaluation"]
    assert sha(SCORER) == parent_report["evaluator_sha256"]
    assert sha(paths["timeline"]) == parent_report["timeline_sha256"]
    source_files = [Path(__file__),INNER/"streaming_3d_v001/events.py",INNER/"streaming_3d_v001/fusion.py"]
    input_seal = dict(inputs={p.relative_to(ROOT).as_posix():sha(p) for p in paths.values()},
        sources={p.relative_to(ROOT).as_posix():sha(p) for p in source_files},spatial={})
    predictions,per_video = [],[]
    all_nominations = []
    decision_seconds = 0.
    fallback_videos,ordinary_unavailable,no_nomination = [],[],[]
    with (output/"video_diagnostics.jsonl").open("x",encoding="utf-8") as diagnostics_stream:
        for vid in sorted(allowed):
            # Never enumerate a mixed directory and then decide whether to use it.
            assert vid in allowed and all(c not in vid for c in "/\\:")
            evidence_path,receipt_path = SPATIAL/vid/"evidence.json",SPATIAL/vid/"receipt.json"
            spatial_receipt = read(receipt_path)
            assert spatial_receipt["video_id"] == vid and spatial_receipt["status"] == "completed"
            assert sha(evidence_path) == spatial_receipt["evidence_sha256"]
            evidence = read(evidence_path)
            assert evidence["video_id"] == vid and evidence["reference_policy"] == "repair"
            for field in ("media_sha256","frame_count","width","height"):
                assert evidence["meta"][field] == videos[vid][field], (vid,field)
            windows = evidence["windows"]
            reliable = {frame:row for frame,row in indexed[vid].items()
                        if row["center_observation"]["conf"] >= .75}
            assert {row["center_frame_id"] for row in windows} == set(reliable), vid
            for row in windows:
                frame = row["center_frame_id"]
                candidate = reliable[frame]
                assert row["candidate_id"] == candidate["candidate_id"]
                assert row["center_pts_seconds"] == videos[vid]["pts_seconds"][frame]
                assert row["center_xy"] == [candidate["center_observation"][k] for k in ("x","y")]
            parent = dict(events=branches[vid]["union"],dense_events=branches[vid]["dense"],
                          window_events=branches[vid]["window"])
            assert [identity(row) for row in parent["events"]] == [identity(row) for row in expected[vid]]
            tick = time.perf_counter()
            result = fuse_result(parent,evidence,minimum_separation_seconds=.08)
            decision_seconds += time.perf_counter()-tick
            fallback = result["fusion_diagnostics"]["exact_2d_fallback"]
            if fallback:
                assert result["events"] is parent["events"] and result["events"] == parent["events"]
                fallback_videos.append(vid)
                (ordinary_unavailable if result["three_d_diagnostics"]["status"] == "unavailable"
                 else no_nomination).append(vid)
            for row in result["events"]:
                frame = row["frame_id"]
                candidate = indexed[vid][frame]
                assert identity(row) == (frame,videos[vid]["pts_seconds"][frame],
                    candidate["center_observation"]["x"],candidate["center_observation"]["y"])
                predictions.append(dict(clip_id=vid,native_frame_id=frame,**row))
            detail = dict(video_id=vid,reference_status=evidence["reference"]["status"],
                windows=len(windows),inferred_windows=result["three_d_diagnostics"]["counts"]["inferred_windows"],
                nominations=len(result["three_d_events"]),input_2d=len(parent["events"]),
                output_events=len(result["events"]),exact_2d_fallback=fallback,
                new_frames=result["fusion_diagnostics"].get("added_frames",[]),
                removed_frames=result["fusion_diagnostics"].get("removed_2d_frames",[]))
            per_video.append(detail)
            all_nominations.extend(dict(video_id=vid,**row) for row in result["three_d_events"])
            diagnostics_stream.write(json.dumps(dict(video_id=vid,
                nomination=result["three_d_diagnostics"],fusion=result["fusion_diagnostics"]),
                ensure_ascii=False,allow_nan=False)+"\n")
            input_seal["spatial"][vid] = dict(evidence_sha256=sha(evidence_path),receipt_sha256=sha(receipt_path),
                table_sha256=spatial_receipt["model_receipt_after"]["table_sha256"],
                lifting_sha256=spatial_receipt["model_receipt_after"]["lifting_sha256"])
    assert len(input_seal["spatial"]) == 121
    save(output/"input_seal.json",input_seal)
    save(output/"predictions.json",predictions)
    save(output/"3d_nominations.json",all_nominations)
    # The fixed protocol and executable decision source must still match the
    # pre-scoring input seal.  No tuning/retry branch exists in this script.
    assert sha(paths["protocol"]) == input_seal["inputs"][paths["protocol"].relative_to(ROOT).as_posix()]
    assert all(sha(path) == input_seal["sources"][path.relative_to(ROOT).as_posix()] for path in source_files)
    spec = importlib.util.spec_from_file_location("frozen_stream3d_timeline_evaluator",SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    after = scorer.evaluate(timeline,predictions,0.)
    assert after["eligible_positive_events"] == 680
    save(output/"strict.json",after)
    old_hits = {row["event_id"] for row in before["matching"]["pairs"]}
    new_hits = {row["event_id"] for row in after["matching"]["pairs"]}
    families = {row["camera_family"]:row for row in before["per_camera_family"]}
    old_outputs,new_outputs = ({key(row):row for row in result["event_outcomes"]} for result in (before,after))
    added = [new_outputs[k] for k in sorted(set(new_outputs)-set(old_outputs))]
    removed = [old_outputs[k] for k in sorted(set(old_outputs)-set(new_outputs))]
    source_change = [dict(camera_family=row["camera_family"],
        delta={k:row[k]-families[row["camera_family"]][k] for k in ("tp","fp","fn","f1")})
        for row in after["per_camera_family"]]
    comparison = dict(recovered_event_ids=sorted(new_hits-old_hits),lost_event_ids=sorted(old_hits-new_hits),
        recovered_events=len(new_hits-old_hits),lost_events=len(old_hits-new_hits),
        aggregate_delta={k:after["metrics_on_evaluable_regions"][k]-before["metrics_on_evaluable_regions"][k]
                         for k in ("tp","fp","fn","f1")},
        source_macro_f1_delta=compact(after)["source_macro_f1"]-compact(before)["source_macro_f1"],
        per_source_changes=source_change,
        added_output_count=len(added),removed_output_count=len(removed),
        added_output_assessments=dict(Counter(row["assessment"] for row in added)),
        removed_output_assessments=dict(Counter(row["assessment"] for row in removed)))
    save(output/"event_differences.json",dict(**comparison,added_outputs=added,removed_outputs=removed))
    report = dict(schema="streaming_3d.cached_fusion.v1",passed=True,
        generated_utc=datetime.now(timezone.utc).isoformat(),
        processed_videos=121,baseline=compact(before),candidate=compact(after),comparison=comparison,
        three_d_nominations=len(all_nominations),
        candidate_window_count=sum(row["windows"] for row in per_video),
        inferred_window_count=sum(row["inferred_windows"] for row in per_video),
        all_reliable_native_candidate_centers_covered=True,
        output_native_frame_pts_xy_identity_exact=True,
        fallback=dict(all_exact=True,video_count=len(fallback_videos),video_ids=fallback_videos,
            ordinary_unavailable_video_ids=ordinary_unavailable,no_valid_nomination_video_ids=no_nomination),
        cached_nomination_and_fusion_seconds=decision_seconds,
        timings_scope="CPU decision on previously generated spatial/2D cache only; not complete inference FPS",
        videos=per_video,input_seal_sha256=sha(output/"input_seal.json"),
        protocol_sha256=sha(paths["protocol"]),source_sha256=input_seal["sources"],
        predictions_sha256=sha(output/"predictions.json"),
        evaluator_sha256=sha(SCORER),timeline_sha256=sha(paths["timeline"]),
        new_scoring_runs=1,reused_baseline_scoring_runs=0,new_model_forward=0,training_runs=0,
        public15_used=False,protected33_used=False,ssh=False,full_video_inference_fps=None,
        official_score=None,independent_generalization=False,
        limitations=["Repeated development121, with existing source-held-out 2D predictions; not an independent blind test.",
            "Known-region temporal evaluation follows the fixed reused-annotation coverage and uncertainty exclusions.",
            "Cached batch geometry is reused; streaming geometry output equivalence and actual runtime require separate checks.",
            "One fixed strict evaluation; no threshold search or weight fitting."])
    save(output/"report.json",report)
    save(EXP/"analysis/cached_fusion_v001.json",report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name",default="cached_fusion_v001")
    args = parser.parse_args()
    if not args.run_name.startswith("cached_fusion_") or any(c not in "abcdefghijklmnopqrstuvwxyz0123456789_" for c in args.run_name):
        raise ValueError("Expected a local cached_fusion run name")
    output = EXP/"runs"/args.run_name
    if output.exists() or (EXP/"analysis/cached_fusion_v001.json").exists():
        raise FileExistsError("Preserve existing frozen evaluation output")
    output.mkdir(parents=True)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),
                  command=sys.argv,source_sha256=sha(Path(__file__)),completed=False,exit_code=1)
    write_status(output/"run_status.json",status)
    tick = time.perf_counter()
    try:
        report = execute(output)
        summary = dict(passed=report["passed"],videos=report["processed_videos"],
            baseline=report["baseline"]["metrics"],candidate=report["candidate"]["metrics"],
            comparison=report["comparison"],fallback_videos=report["fallback"]["video_count"],
            nominations=report["three_d_nominations"],decision_seconds=report["cached_nomination_and_fusion_seconds"])
        message = json.dumps(summary,ensure_ascii=False,allow_nan=False)
        (output/"console.log").write_text(message+"\n",encoding="utf-8")
        print(message,flush=True)
        status.update(completed=True,exit_code=0)
    except BaseException:
        status["error"] = traceback.format_exc()
        (output/"console.log").write_text(status["error"],encoding="utf-8")
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-tick)
        write_status(output/"run_status.json",status)
        (output/"exit_code.txt").write_text(str(status["exit_code"])+"\n",encoding="ascii")
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
