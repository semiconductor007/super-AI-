"""Run one frozen CHANNEL front-end capture on the existing external130 media."""
import argparse
from datetime import datetime, timezone
import math
from pathlib import Path
import shutil
import signal
import sys
import time
import traceback

import run_external130_batch as previous


ENTRY = "participant.channel_external_capture_v001:Solution"
REMOTE_MEDIA = Path("/mnt/storage/experiments/20261109_external130_fixed_comparison/"
                    "server_batches/external130_v001/bundle/input/external130")
REMOTE_TIMEOUT = 900


def verify_inputs(data, media):
    previous.exact(media / "manifest.json", data["manifest_sha256"])
    clips = data["clips"]
    manifest = previous.read(media / "manifest.json")["videos"]
    ids = data["video_ids"]
    if (len(manifest) != 130 or len(clips) != 130 or len(set(ids)) != 130 or
            [row["video_id"] for row in manifest] != ids or
            [row["video_id"] for row in clips] != ids or
            sum(row["n_frames"] for row in clips) != 16126):
        raise ValueError("External130 manifest membership or frame count changed")
    for clip, row in zip(clips, manifest):
        keys = ("video_id", "path", "width", "height", "n_frames", "fps")
        if any(clip[key] != row[key] for key in keys):
            raise ValueError("External130 clip metadata changed")
        previous.exact(previous.contained(media, clip["path"]), clip["sha256"], clip["bytes"])


def verify_runtime(arm, workspace=None):
    source = workspace / arm["local_runtime"] if workspace else Path(arm["server_runtime"])
    fallback_assets = {"basketball/participant/weights/player.onnx", "pingpang/participant/weights/ball.onnx"}
    for row in arm["files"]:
        path = previous.contained(source, row["path"])
        if workspace and row["path"] in fallback_assets and not path.exists():
            path = previous.contained(workspace / "participant", row["path"])
        previous.exact(path, row["sha256"], row["bytes"])


def validate_capture(capture, clip):
    video, observations = capture["video"], capture["observations"]
    channels, candidates = capture["channels"], capture["candidates"]
    vid, n, w, h = (clip[k] for k in ("video_id", "n_frames", "width", "height"))
    if tuple(video[k] for k in ("clip_id", "frame_count", "width", "height", "media_sha256")) != (
            vid, n, w, h, clip["sha256"]):
        raise ValueError(f"{vid}: captured media identity differs")
    pts = video["pts_seconds"]
    if (len(pts) != n or not all(math.isfinite(x) for x in pts) or
            any(y <= x for x, y in zip(pts, pts[1:])) or len(observations) != n or len(channels) != n):
        raise ValueError(f"{vid}: incomplete or nonmonotonic native capture")
    for i, (row, channel) in enumerate(zip(observations, channels)):
        center = i - 1 if i else None
        center_pts = pts[center] if center is not None else None
        keys = ("video_id", "input_frame", "input_pts_seconds", "native_frame", "native_pts_seconds", "center_is_padding", "width", "height")
        if tuple(row[k] for k in keys) != (vid, i, pts[i], center, center_pts, i == 0, w, h):
            raise ValueError(f"{vid}: original observation alignment differs at input {i}")
        samples = {v["channel"]: v["all_pixel"] for v in channel["samples"]}
        expected_channels = ([0] if i + 2 < n else []) + ([1] if i + 1 < n else []) + [2]
        if ((channel["native_frame"], channel["native_pts_seconds"]) != (i, pts[i]) or
                list(samples) != expected_channels or len(samples) != len(channel["samples"])):
            raise ValueError(f"{vid}: temporal-channel alignment differs at native frame {i}")
        if i + 1 < n and samples[1] != observations[i + 1]["detection"]:
            raise ValueError(f"{vid}: original ch1 differs from the observer at native frame {i}")
    previous_center = -1
    for row in candidates:
        center = row["native_frame"]
        if not previous_center < center < n - 1:
            raise ValueError(f"{vid}: invalid P1 candidate ordering")
        old = observations[center + 1]["detection"]
        expected = (f"{vid}:{center}", vid, pts[center], w, h)
        keys = ("candidate_id", "video_id", "native_pts_seconds", "width", "height")
        if (old is None or tuple(row[k] for k in keys) != expected or
                row["center_observation"] != dict(input_frame=center + 1, **old)):
            raise ValueError(f"{vid}: P1 candidate changed at native frame {center}")
        previous_center = center
    return len(candidates)


def validate_all(output, data):
    summary = previous.validate_arm_output(output, data)
    if summary["predictions"] != 0:
        raise ValueError("Capture-only entry emitted predictions")
    folder = output / "captures"
    if {p.name for p in folder.iterdir()} != {vid + ".json" for vid in data["video_ids"]}:
        raise ValueError("Capture files are incomplete or include out-of-scope clips")
    records = []
    for clip in data["clips"]:
        vid = clip["video_id"]
        path = folder / (vid + ".json")
        records.append(dict(video_id=vid, frames=clip["n_frames"], sha256=previous.sha(path),
                            p1_candidates=validate_capture(previous.read(path), clip)))
    previous.save(output / "capture_manifest.json", dict(schema="external130_channel_capture.v1",
                   clips=records, videos=len(records), frames=sum(r["frames"] for r in records)))
    return dict(summary, captures_sha256=previous.sha(output / "capture_manifest.json"),
                p1_candidates=sum(r["p1_candidates"] for r in records), capture_only=True,
                speed_scope="Observation capture with no event decisions, not competition inference FPS")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-workspace", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.execute and (args.local_workspace or sys.platform != "linux"):
        parser.error("Execution requires the Linux GPU environment")
    bundle, output = args.bundle_root.resolve(), args.output.resolve()
    if output == bundle or bundle in output.parents:
        parser.error("Output must be outside the sealed bundle")
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    report = dict(schema="external130_channel_capture_run.v1", completed=False,
                  plan_validated=False, model_runs_started=0, training_runs=0, scoring_runs=0,
                  decoder="gpu", GT_read=False, protected33_used=False,
                  started_at_utc=datetime.now(timezone.utc).isoformat(), checks=[])
    try:
        payload = previous.verify_payload(bundle)
        plan_path = bundle / "capture_plan.json"
        previous.exact(plan_path, payload["capture_plan_sha256"])
        plan = previous.read(plan_path)
        arm, data, engine = plan["arm"], plan["data"], plan["engine"]
        workspace = args.local_workspace.resolve() if args.local_workspace else None
        media = workspace / data["original_directory"] if workspace else REMOTE_MEDIA
        if (plan["schema"] != "external130_capture_plan.v1" or arm["name"] != "CHANNEL_TABLE" or
                plan["entrypoint"] != ENTRY or engine["sha256"] != previous.ENGINE_SHA or
                engine["bytes"] != previous.ENGINE_BYTES):
            raise ValueError("Frozen CHANNEL capture plan differs")
        verify_inputs(data, media)
        verify_runtime(arm, workspace)
        if not workspace:
            previous.exact(Path(engine["server_path"]), engine["sha256"], engine["bytes"])
        runtime_root = bundle.parent / "runtime_versions"
        runtime = runtime_root / arm["name"] / "participant"
        env = previous.environment_for(arm)
        command = [sys.executable, "-B", str(runtime / "pingpang/run.py"), "--input", str(media),
                   "--output", str(output), "--solution", ENTRY, "--decoder", "gpu",
                   "--timeout-sec", str(REMOTE_TIMEOUT)]
        previous.save(output / "execution.json", dict(command=command, entrypoint=ENTRY,
                      engine_sha256=engine["sha256"], input_manifest_sha256=data["manifest_sha256"],
                      runtime_file_count=len(arm["files"]), labels_included=False))
        report.update(plan_validated=True, expected_videos=130, expected_frames=16126,
                      capture_plan_sha256=payload["capture_plan_sha256"],
                      runtime_file_count=len(arm["files"]))
        if args.execute:
            signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("Batch terminated")))
            helper = previous.helper_module()
            previous.save(output / "batch_receipt.json", report)

            def check(command, name, cwd):
                result = helper.command(command, output / "checks" / (name + ".log"), 120, env, cwd=cwd)
                report["checks"].append(dict(name=name, **result))
                previous.save(output / "batch_receipt.json", report)
                if result["exit_code"] or result["stop_reason"]:
                    raise RuntimeError("Capture preflight failed: " + name)

            check(["nvidia-smi", "-L"], "gpu_inventory", Path(arm["server_runtime"]))
            check(["nvidia-smi", "--id=0", "--query-compute-apps=pid,process_name",
                   "--format=csv,noheader"], "gpu_busy", Path(arm["server_runtime"]))
            busy = (output / "checks/gpu_busy.log").read_text(encoding="utf-8").strip()
            if busy and busy != "No running processes found":
                raise RuntimeError("GPU0 workload exists; no capture launched")
            previous.copy_runtimes(dict(arms=[arm]), runtime_root)
            entry = runtime / "pingpang/participant/channel_external_capture_v001.py"
            shutil.copyfile(bundle / "code/capture_solution.py", entry)
            previous.exact(entry, previous.sha(bundle / "code/capture_solution.py"))
            for task in ("pingpang", "basketball"):
                check([sys.executable, "-B", str(runtime / task / "integrity.py"), "--verify"], task + "_integrity", runtime)
                check([sys.executable, "-B", str(runtime / task / "scripts/check_env.py")], task + "_environment", runtime)
            target = previous.contained(output / "trt_cache", engine["relative_cache_path"])
            target.parent.mkdir(parents=True)
            shutil.copyfile(engine["server_path"], target)
            previous.exact(target, engine["sha256"], engine["bytes"])
            report["model_runs_started"] = 1
            previous.save(output / "batch_receipt.json", report)
            result = helper.command(command, output / "console.log", REMOTE_TIMEOUT + 30, env,
                                    monitor_fallback=True, resource_path=output / "resource_samples.jsonl", cwd=runtime)
            (output / "exit_code.txt").write_text(str(result["exit_code"]) + "\n", encoding="ascii")
            report["runner"] = result
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Official capture runner failed")
            report["validation"] = validate_all(output, data)
            previous.exact(target, engine["sha256"], engine["bytes"])
            for row in arm["files"]:
                previous.exact(previous.contained(runtime, row["path"]), row["sha256"], row["bytes"])
            report["completed"] = True
        report["exit_code"] = 0
        return 0
    except BaseException as error:
        report.update(exit_code=1, error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - started)
        previous.save(output / "batch_receipt.json", report)
        (output / "batch.exit_code.txt").write_text(str(report["exit_code"]) + "\n", encoding="ascii")
        print({key: report.get(key) for key in ("completed", "plan_validated", "exit_code", "error")}, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
