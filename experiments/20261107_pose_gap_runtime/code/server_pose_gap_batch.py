"""Fixed ABBA public regression, then a separate native121 heatmap diagnostic."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
import traceback

if not (Path(__file__).parent / "server_dense_batch.py").is_file():
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
        "experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/code"))
import server_dense_batch as previous
from public_heads_batch import IDS, exact, sha, save, command, clean_environment

ARMS = {"MASKED_GAP_A": "participant.masked_gap_v001.solution:Solution",
        "POSE_GAP_A": "participant.pose_gap_v001.solution:Solution",
        "POSE_GAP_B": "participant.pose_gap_v001.solution:Solution",
        "MASKED_GAP_B": "participant.masked_gap_v001.solution:Solution"}
MODE = "dense_gap_then_pose_originals"
GAP_MODE = "dense_context_union_masked_gap"
_verify_assets = previous.verify_assets
_validate_decisions = previous.validate_decisions


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def verify_assets(bundle, *, allow_missing_external=False):
    inventory, plan, index = _verify_assets(bundle, allow_missing_external=allow_missing_external)
    if (plan["model_runs"] != 4 or plan["runs_per_arm"] != 1 or plan["GT_read"] is not False
            or plan["masked_gap_asset"]["decision_mode"] != GAP_MODE
            or any(plan["head_assets"][arm] != plan["head_assets"]["DENSE_UNION"] for arm in ARMS)):
        raise ValueError("Fixed four-arm model scope differs")
    for name in ("masked_gap_asset", "pose_head_asset"):
        exact(bundle / plan[name]["path"], plan[name]["sha256"])
    visual = plan["pose_visual_asset"]
    if not allow_missing_external or (bundle / visual["path"]).exists():
        exact(bundle / visual["path"], visual["sha256"])
    probe = read(bundle / "data/ball_channels_plan.json")
    if probe["videos"] != 121 or probe["frames"] != 19778 or probe["checks"]["passed"] is not True:
        raise ValueError("Native121 diagnostic preparation differs")
    for item in probe["local_inputs"].values():
        exact(bundle / "data" / item["path"], item["sha256"])
    project = bundle / "version/participant/pingpang"
    for name, digest in {**probe["official_runtime_sha256"], **probe["probe_runtime_sha256"]}.items():
        exact(project / name, digest)
    return inventory, plan, index


def validate_decisions(folder, index, plan, arm):
    # The inherited dense receipt describes final outputs; the gap receipt
    # describes its earlier admission, before any pose rejection.
    result = _validate_decisions(folder, index, plan, "DENSE_UNION")
    pose_enabled = arm.startswith("POSE_")
    status = read(folder / "run_status.json")
    info = status["solution_info"]["masked_gap"]
    if (info["decision_mode"] != GAP_MODE or info["model_sha256"] != plan["masked_gap_asset"]["sha256"]
            or not info["original_2d_events_preserved"] or info["release"] != "finish_video"
            or info["nominal_fps_used"] or info["extra_rgb_decode"]
            or info["table_model_loaded"] or info["lifting_model_loaded"]):
        raise ValueError("Inherited gap model identity or admission differs")
    gap_dir, pose_dir = folder / "masked_gap_v001", folder / "pose_gap_v001"
    wanted = {vid + ".json" for vid in IDS}
    if {p.name for p in gap_dir.glob("*.json")} != wanted:
        raise ValueError("Gap receipts incomplete")
    if pose_enabled:
        actual = status["solution_info"]["pose_gap"]
        if (actual["decision_mode"] != MODE or actual["head_sha256"] != plan["pose_head_asset"]["sha256"]
                or actual["pose_sha256"] != plan["pose_visual_asset"]["sha256"]
                or not actual["gap_events_untouched"] or actual["readmission"]
                or not actual["summary44_reused"] or not actual["additional_rgb_decode"]
                or actual["pose_batch_size"] != 1 or actual["release"] != "finish_video"):
            raise ValueError("Pose implementation or model identity differs")
        if {p.name for p in pose_dir.glob("*.json")} != wanted:
            raise ValueError("Pose receipts incomplete")
    predictions = [json.loads(s) for s in (folder / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if s]
    rejected = pose_calls = 0
    for clip in index["clips"]:
        vid = clip["video_id"]
        gap = read(gap_dir / (vid + ".json"))
        count = sum(p["video_id"] == vid for p in predictions)
        if (gap["schema"] != "masked_gap_runtime.v1" or gap["decision_mode"] != GAP_MODE
                or gap["old_event_count"] + gap["added_event_count"] != gap["new_event_count"]
                or gap["added_event_count"] != len(gap["accepted_ids"])
                or len(gap["decisions"]) != len(gap["proposals"])):
            raise ValueError("Gap receipt counts differ")
        if not pose_enabled:
            if gap["new_event_count"] != count:
                raise ValueError("Control output count differs")
            continue
        row = read(pose_dir / (vid + ".json"))
        decisions = row["decisions"]
        actual_rejected = {d["candidate_id"] for d in decisions if d["reject"]}
        if (row["schema"] != "pose_gap_runtime.v1" or row["decision_mode"] != MODE
                or row["video_id"] != vid or row["original_events"] != gap["old_event_count"]
                or row["parent_events"] != gap["new_event_count"] or row["selected_events"] != count
                or row["selected_events"] != row["parent_events"] - len(actual_rejected)
                or row["new_gap_events"] != gap["added_event_count"]
                or set(row["gap_ids"]) != set(gap["accepted_ids"])
                or set(row["rejected_ids"]) != actual_rejected or actual_rejected & set(row["gap_ids"])
                or not row["gap_records_unchanged"] or not row["existing_records_unchanged"]
                or row["readmission"] or not row["summary44_reused"] or row["build_inputs_calls"] != 1
                or len(decisions) != row["original_events"]
                or row["timing_seconds"]["pose_calls"] != len(decisions)):
            raise ValueError("Pose coverage, output or gap preservation differs")
        if any(d["reject"] != (d["has_pose"] and d["probabilities"][1] > .5) for d in decisions):
            raise ValueError("Frozen pose rejection differs")
        rejected += len(actual_rejected)
        pose_calls += len(decisions)
    result.update(masked_gap=True, pose_enabled=pose_enabled, rejected=rejected, pose_calls=pose_calls)
    return result


previous.ARMS = ARMS
previous.verify_assets = verify_assets
previous.validate_decisions = validate_decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    begin = time.perf_counter()
    report = dict(completed=False, execute_requested=args.execute, model_runs_started=0,
        started_at_utc=datetime.now(timezone.utc).isoformat(), training_runs=0,
        scoring_runs=0, GT_read=False, protected33_used=False)
    try:
        argv = sys.argv
        sys.argv = [str(Path(__file__)), "--bundle-root", str(bundle), "--output", str(output / "public15")]
        if args.execute:
            sys.argv.append("--execute")
        try:
            code = previous.main()
        finally:
            sys.argv = argv
        public = read(output / "public15/batch_receipt.json")
        report.update(model_runs_started=public["model_runs_started"],
            public_model_runs_started=public["model_runs_started"],
            model_runs_started_scope="Public15 complete-pipeline runs only; diagnostic forwards counted separately",
            public15=public)
        if code:
            raise RuntimeError("Public15 batch failed; preserve evidence and stop")
        if not args.execute:
            report.update(plan_validated=True, exit_code=0)
            return 0
        repeats = {}
        for prefix in ("MASKED_GAP", "POSE_GAP"):
            a = output / "public15" / (prefix + "_A") / "predictions.jsonl"
            b = output / "public15" / (prefix + "_B") / "predictions.jsonl"
            repeats[prefix] = dict(predictions_byte_equal=a.read_bytes() == b.read_bytes(),
                                   first_sha256=sha(a), second_sha256=sha(b))
        report.update(repeats=repeats, phase="ball_channels")
        save(output / "batch_receipt.json", report)
        probe_plan = read(bundle / "data/ball_channels_plan.json")
        probe_cmd = [sys.executable, "-u", "-B", str(bundle / "code/probe_ball_channels.py"),
            "--plan", str(bundle / "data/ball_channels_plan.json"),
            "--project", str(bundle / "version/participant/pingpang"),
            "--output", str(output / "ball_channels")]
        env = clean_environment()
        env["CUDA_VISIBLE_DEVICES"] = "0"
        result = command(probe_cmd, output / "ball_channels.log", probe_plan["runner"]["timeout_seconds"], env,
            monitor_fallback=True, resource_path=output / "ball_channels_resources.jsonl",
            cwd=bundle / "version/participant")
        report["ball_channels"] = result
        if result["exit_code"] or result["stop_reason"]:
            raise RuntimeError("Ball-channel diagnostic failed; preserve evidence and stop")
        summary = read(output / "ball_channels/summary.json")
        if (summary["videos"] != 121 or summary["frames"] != 19778 or summary["labels_read"]
                or summary["event_predictions_written"] or not summary["pts_match_all"]):
            raise ValueError("Diagnostic completion differs from fixed scope")
        report["ball_channels"].update(videos=121, frames=19778,
            summary_sha256=sha(output / "ball_channels/summary.json"))
        report.update(diagnostic_model_calls=summary["model_calls"],
                      diagnostic_warmup_calls=summary["warmup_calls"])
        verify_assets(bundle)
        report.update(completed=True, exit_code=0, phase="completed")
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), batch_wall_seconds=time.perf_counter()-begin)
        save(output / "batch_receipt.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
