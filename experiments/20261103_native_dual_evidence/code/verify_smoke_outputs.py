"""Independently verify a completed smoke batch; no labels, fitting or scoring."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import sys
import traceback


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def finite_tree(value):
    if isinstance(value, float):
        require(math.isfinite(value), "Nonfinite evidence value")
    elif isinstance(value, dict):
        for item in value.values():
            finite_tree(item)
    elif isinstance(value, list):
        for item in value:
            finite_tree(item)


COUNT_KEYS = ("table_model_attempts", "table_model_completed", "lifting_model_attempts",
              "lifting_model_completed", "lifting_windows_attempted", "lifting_windows_completed")
MODEL_IDENTITY_KEYS = ("table_sha256", "lifting_sha256", "dependency_sha256", "device", "torch",
                       "numpy", "opencv", "batch_size", "torch_threads", "cv_threads",
                       "strict_load", "warmup_calls", "pretrained_backbone_download")


def valid_seconds(value, name, positive=False):
    require(isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
            and (value > 0 if positive else value >= 0), "Invalid timing: " + name)
    return value


def counts_of(receipt, identity):
    require(all(receipt[k] == identity[k] for k in MODEL_IDENTITY_KEYS), "Model identity changed during batch")
    counts = receipt["counts"]
    require(set(counts) == set(COUNT_KEYS) and all(type(counts[k]) is int and counts[k] >= 0 for k in COUNT_KEYS),
            "Invalid model attempt/completion counters")
    return counts


def execution_receipts(bundle, run, plan, status):
    """Check collected outer execution, pre-model gates and immutable load identity."""
    require((run.parent / "launcher_exit_code.txt").read_text().strip() == "0", "Actual outer launcher exit is not zero")
    outer = load(run.parent / "launcher_timing.json")
    require(type(outer["exit_code"]) is int and outer["exit_code"] == 0, "Outer timing exit differs")
    wall = valid_seconds(outer["process_wall_seconds"], "outer process wall", positive=True)
    inner_wall = valid_seconds(status["runner_wall_seconds"], "runner wall", positive=True)
    require(wall >= inner_wall, "Outer full-process wall is shorter than runner wall")
    require(status["input_identity_verified"] is True and status["models_closed"] is True and
            status["model_load_attempts"] == 1 and status["automatic_retries"] == 0 and
            status["automatic_expansion"] is False, "Execution lifecycle differs from frozen plan")
    runtime_plan = load(run / "plan.json")
    require(runtime_plan["execute"] is True and runtime_plan["smoke_video_ids"] == plan["smoke_video_ids"] and
            runtime_plan["fixed_resources"] == plan["fixed_resources"] and
            runtime_plan["rules_snapshot_sha256"] == sha(bundle / "rules/AGENTS.md"), "Executed plan differs")
    commands = runtime_plan["commands"]
    require(len(commands) == 6 and commands[:2] == [["nvidia-smi", "-L"],
            ["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]], "GPU preflight commands differ")
    python = commands[2][0]
    require(isinstance(python, str) and PurePosixPath(python).is_absolute() and
            re.fullmatch(r"python(?:\d+(?:\.\d+)*)?", PurePosixPath(python).name), "Preflight Python executable is invalid")
    expected = []
    for task in ("pingpang", "basketball"):
        expected.extend([[python, "-B", f"/mnt/storage/participant/{task}/integrity.py", "--verify"],
                         [python, "-B", f"/mnt/storage/participant/{task}/scripts/check_env.py"]])
    require(commands[2:] == expected, "Official two-task preflight command set differs")
    checks = []
    for i, command in enumerate(commands):
        stem = run / "checks" / f"preflight_{i:02d}"
        cmd = load(stem.with_suffix(".command.json"))
        receipt = load(stem.with_suffix(".receipt.json"))
        log = stem.with_suffix(".log")
        require(cmd["argv"] == command and type(cmd["pid"]) is int and cmd["pid"] > 0, "Preflight command/PID differs")
        require(type(receipt["exit_code"]) is int and receipt["exit_code"] == 0, "Preflight failed")
        valid_seconds(receipt["wall_seconds"], "preflight wall")
        require(log.is_file(), "Preflight console evidence is missing")
        if i == 1:
            require(not log.read_text(encoding="utf-8", errors="replace").strip(), "Preflight observed existing GPU work")
        checks.append({"index": i, "argv": command, "exit_code": 0, "log_sha256": sha(log)})
    env = load(run / "environment.json")
    require(env["torch"].split("+")[0] == "2.1.2" and env["numpy"] == "1.26.4" and env["pyav"] == "17.1.0",
            "Fixed torch/numpy/PyAV environment differs")
    require(env["physical_gpu"] == 0 and env["cv_threads"] == 1 and env["torch_threads"] == 2, "Fixed resource settings differ")
    loaded = load(run / "models_loaded.json")
    protocol = load(bundle / "data/evidence_protocol_v001.json")
    require(loaded["table_sha256"] == protocol["models"]["table_public_sha256"] and
            loaded["lifting_sha256"] == protocol["models"]["lifting_public_sha256"] and
            loaded["dependency_sha256"] == protocol["models"]["dependencies_sha256"], "Loaded public asset identities differ")
    require(loaded["device"] == "cuda:0" and loaded["batch_size"] == 16 and loaded["torch_threads"] == 2 and
            loaded["cv_threads"] == 1 and loaded["strict_load"] is True and loaded["warmup_calls"] == 0 and
            loaded["pretrained_backbone_download"] is False, "Loaded model execution contract differs")
    require(all(loaded[k] == env[k] for k in ("torch", "numpy", "opencv")), "Load/environment versions differ")
    require(all(v == 0 for v in counts_of(loaded, loaded).values()), "Model calls occurred before first video")
    return {"outer_process_wall_seconds": wall, "outer_exit_code": 0, "preflight": checks,
            "environment": env, "models_closed": True}, loaded


def verify(bundle, run):
    plan = load(bundle / "data/evidence_plan_v001.json")
    status = load(run / "batch_status.json")
    require(status["completed"] and status["exit_code"] == 0 and status["execute_requested"], "Batch did not complete actual execution")
    require((run / "exit_code.txt").read_text().strip() == "0", "Actual runner exit record is not zero")
    for key, rel in (("plan_sha256", "data/evidence_plan_v001.json"),
                     ("protocol_sha256", "data/evidence_protocol_v001.json"),
                     ("payload_manifest_sha256", "PAYLOAD_MANIFEST.json"),
                     ("raw_ball_sha256", "data/probe_raw_ball.jsonl")):
        require(status[key] == sha(bundle / rel), "Batch identity mismatch: " + key)
    require(status["training_runs"] == status["scoring_runs"] == 0 and not status["event_outputs"], "Unexpected training, scoring or event output")
    execution, loaded = execution_receipts(bundle, run, plan, status)
    previous_counts = dict(loaded["counts"])
    ids = plan["smoke_video_ids"]
    require(len(ids) == len(set(ids)) == 10 and [v["video_id"] for v in status["videos"]] == ids, "Batch video order/scope differs")
    videos = {v["clip_id"]: v for v in load(bundle / "data/videos.json")["clips"]}
    candidates = {}
    for line in (bundle / "data/candidates.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        if c["video_id"] in ids:
            require(c["candidate_id"] not in candidates, "Duplicate candidate identity")
            candidates[c["candidate_id"]] = c
    require(len(candidates) == 143, "Smoke candidate count differs")
    grouped = {v["video_id"]: v["camera_family"] for v in plan["videos"]}
    states, reasons, table_reasons = Counter(), Counter(), Counter()
    rows = []
    frame_total = table_attempts = inferred = 0
    seen = set()
    for entry in status["videos"]:
        vid = entry["video_id"]
        folder = run / "videos" / vid
        receipt, evidence = load(folder / "receipt.json"), load(folder / "evidence.json")
        require(receipt == entry and entry["status"] == "completed", "Per-video receipt differs from final status")
        require(entry["evidence_sha256"] == sha(folder / "evidence.json"), "Evidence SHA mismatch")
        require(entry["rgb_hashes_sha256"] == sha(folder / "rgb_frames.jsonl"), "RGB hash log mismatch")
        finite_tree(evidence)
        meta = videos[vid]
        require(evidence["video_id"] == vid and evidence["meta"]["media_sha256"] == meta["media_sha256"], "Evidence media identity differs")
        require(evidence["resource_policy"]["per_video_caches_released"] is True, "Per-video caches were not released")
        require("events" not in evidence, "Unexpected event decisions in evidence")
        rgb_rows = [json.loads(line) for line in (folder / "rgb_frames.jsonl").read_text().splitlines()]
        require(len(rgb_rows) == meta["frame_count"], "Incomplete decoded RGB rows")
        for frame, row in enumerate(rgb_rows):
            require(row["frame_id"] == frame and abs(row["pts_seconds"] - meta["pts_seconds"][frame]) <= 1e-9,
                    "Decoded native frame/PTS mismatch")
            require(len(row["rgb_sha256"]) == 64, "Invalid RGB digest")
        decoded = load(folder / "rgb_frames.receipt.json")
        require(decoded["completed"] and decoded["frames"] == len(rgb_rows) and
                decoded["rgb_hash_file_sha256"] == sha(folder / "rgb_frames.jsonl"), "Decode receipt differs")
        for image in evidence["image_identity"]["source_frames"]:
            require(image["rgb_sha256"] == rgb_rows[image["frame_id"]]["rgb_sha256"], "Model source RGB differs from decoded RGB log")
        actual_ids = set()
        local_states, local_reasons = Counter(), Counter()
        for window in evidence["windows"]:
            cid = window["candidate_id"]
            require(cid in candidates and cid not in seen, "Missing/duplicate/out-of-scope candidate")
            candidate = candidates[cid]
            fid = candidate["native_frame"]
            require(candidate["video_id"] == vid and window["center_frame_id"] == fid and
                    window["center_pts_seconds"] == meta["pts_seconds"][fid] and
                    window["center_xy"] == [candidate["center_observation"]["x"], candidate["center_observation"]["y"]],
                    "Candidate center was shifted or coordinates changed")
            state = window["status"]
            require(state in ("inferred", "unavailable"), "Completed candidate remains not_attempted or invalid")
            require(bool(window["model_available"]) == (state == "inferred"), "3D availability mismatch")
            if state == "inferred":
                fs, times, xyz = window["native_frames"], window["actual_times_seconds"], window["raw_xyz_m"]
                require(len(fs) == len(set(fs)) == len(times) == len(xyz) and fs == sorted(fs), "3D token identities differ")
                require(len(window["legacy_world_xyz_m"]) == len(fs) and len(window["legacy_z_bottom_m"]) == len(fs),
                        "3D converted output lengths differ")
                require(fid in fs and fs[window["center_token_index"]] == fid, "3D center token is not original center")
                require(len(fs) >= 5 and sum(f < fid for f in fs) >= 2 and sum(f > fid for f in fs) >= 2, "3D context gate failed")
                for f, t, point, world, bottom in zip(fs, times, xyz, window["legacy_world_xyz_m"], window["legacy_z_bottom_m"]):
                    require(t == meta["pts_seconds"][f] and abs(t-meta["pts_seconds"][fid]) <= .16 + 1e-9, "3D token native time differs")
                    require(len(point) == len(world) == 3 and all(isinstance(x, (int, float)) and math.isfinite(x) for x in point), "Invalid XYZ output")
                    expected = [.7625-point[1], point[0]+1.37, point[2]-.76]
                    require(all(math.isclose(a, b, rel_tol=5e-7, abs_tol=1e-6) for a, b in zip(world, expected)) and
                            math.isclose(bottom, world[2]-.02, rel_tol=5e-7, abs_tol=1e-6), "XYZ coordinate conversion differs")
                inferred += 1
            else:
                require(isinstance(window["reason"], str) and window["reason"] and window["raw_xyz_m"] is None,
                        "Unavailable 3D has fabricated values or no reason")
                local_reasons[window["reason"]] += 1
            local_states[state] += 1
            actual_ids.add(cid)
            seen.add(cid)
        require(actual_ids == {cid for cid, c in candidates.items() if c["video_id"] == vid}, "Per-video candidate set differs")
        require(dict(local_states) == entry["window_statuses"] and dict(local_reasons) == entry["unknown_reasons"], "Window summary differs")
        attempts = evidence["reference"]["attempts"]
        priority = list(dict.fromkeys([meta["frame_count"]//2, meta["frame_count"]//4, 3*meta["frame_count"]//4, 0, meta["frame_count"]-1]))
        require([r["frame_id"] for r in attempts] == priority[:len(attempts)] and len(attempts) <= 5, "Reference selection changed")
        for attempt in attempts:
            table_reasons[attempt["geometry"]["reason"]] += 1
        before = counts_of(entry["model_receipt_before"], loaded)
        after = counts_of(entry["model_receipt_after"], loaded)
        require(before == previous_counts, "Per-video model counter chain is discontinuous")
        n_inferred = local_states["inferred"]
        n_calls = (n_inferred + 15) // 16
        expected_delta = dict(zip(COUNT_KEYS, [len(attempts), len(attempts), n_calls, n_calls, n_inferred, n_inferred]))
        require(all(after[k] - before[k] == expected_delta[k] for k in COUNT_KEYS), "Per-video model calls/windows disagree with batch16 outputs")
        previous_counts = dict(after)
        states.update(local_states)
        reasons.update(local_reasons)
        table_attempts += len(attempts)
        frame_total += len(rgb_rows)
        rows.append({"video_id": vid, "camera_family": grouped[vid], "frames": len(rgb_rows),
                     "candidate_windows": len(actual_ids), "window_statuses": dict(local_states),
                     "unavailable_reasons": dict(local_reasons), "table_reference_attempts": len(attempts),
                     "selected_reference": evidence["reference"]["selected_frame_id"],
                     "wall_seconds": entry["wall_seconds"], "timing_seconds": evidence["timing_seconds"]})
    require(frame_total == 3080 and seen == set(candidates), "Incomplete smoke result")
    model_counts = status["models_final"]["counts"]
    require(counts_of(status["models_final"], loaded) == previous_counts, "Final model counter chain differs")
    require(model_counts["table_model_attempts"] == table_attempts <= 50 and model_counts["lifting_windows_attempted"] == inferred <= 143,
            "Model attempts exceed frozen budget or disagree with outputs")
    require(model_counts["table_model_completed"] == model_counts["table_model_attempts"] and
            model_counts["lifting_model_completed"] == model_counts["lifting_model_attempts"] and
            model_counts["lifting_windows_completed"] == inferred,
            "Completed batch model counts contain failed or unaccounted attempts")
    return {"schema": "native_dual_smoke_independent_review.v1", "passed": True,
            "videos": 10, "native_frames": frame_total, "candidate_windows": len(seen),
            "window_statuses": dict(states), "unavailable_reasons": dict(reasons),
            "table_reference_attempt_reasons": dict(table_reasons), "model_counts": model_counts,
            "per_video": rows, "runner_wall_seconds": status["runner_wall_seconds"], "execution_verification": execution,
            "resource_observed_peaks": status["resource_observed_peaks"],
            "evidence_only": True, "labels_read": False, "new_training_or_inference": False,
            "limits": ["Inferred 3D is not verified physically correct", "Ten preselected videos are not all121",
                       "Unavailable samples remain in the development pool", "No event precision/F1 or full-chain FPS measured",
                       "No historical per-frame RGB hash equality established"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Preserve prior verification output")
    args.output.mkdir(parents=True)
    receipt = {"started_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
               "code_sha256": sha(Path(__file__)), "exit_code": 1, "passed": False}
    try:
        report = verify(args.bundle_root.resolve(), args.run_root.resolve())
        target = args.output / "report.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        receipt.update(passed=True, exit_code=0, report_sha256=sha(target),
                       batch_status_sha256=sha(args.run_root / "batch_status.json"))
        print(json.dumps({k: report[k] for k in ("passed", "videos", "native_frames", "candidate_windows", "window_statuses", "unavailable_reasons")}))
    except BaseException:
        receipt["traceback"] = traceback.format_exc()
        print(receipt["traceback"])
    finally:
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        (args.output / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return receipt["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
