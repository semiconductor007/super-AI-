"""Bounded, GT-free public15 ABBA execution using an immutable prior bundle.

No training, accuracy scoring or retries. Fallback/build results are rejected;
the unchanged framework can begin a build before the log monitor terminates it.
The original runner and 73 previous runtime assets remain byte-identical.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path, PurePosixPath
import shutil
import signal
import sys
import time
import traceback

ORDER = ["A1", "B1", "B2", "A2"]
ENTRIES = {"A": "participant.heads_joint:Solution", "B": "participant.heads_worker_joint:Solution"}
OLD_MANIFEST_SHA = "6f4a879831f46ef6c7be38bf782e5722597e55283c1cd165e8b00e41106322c22"
OLD_HELPER_SHA = "237e1eceb1112f33724615afef39ebebcfc5d6942de255b21502ba5552a805d6"
OLD_RUNTIME_SHA = "e41bcbb4162099459dbb63ccef83ddec7ee38c361acde361f683dfb8d58eb8e7"
SCORE_ATOL, SCORE_RTOL = 1e-7, 1e-6


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def contained(root, name):
    p = PurePosixPath(name)
    if not name or p.is_absolute() or ".." in p.parts or "\\" in name or ":" in name or str(p) != name:
        raise ValueError("Unsafe relative path")
    root = Path(root).absolute()
    for component in (root, *root.parents):
        if component.is_symlink():
            raise ValueError("Symlink root/ancestor prohibited")
    target = root
    for part in p.parts:
        target = target / part
        if target.is_symlink():
            raise ValueError("Symlink member prohibited")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Path escapes root")
    return target


def verify_rows(root, rows, exact_inventory=True):
    names = [r["path"] for r in rows]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate manifest member")
    for row in rows:
        p = contained(root, row["path"])
        if not p.is_file() or p.stat().st_size != row["bytes"] or sha(p) != row["sha256"]:
            raise ValueError("Frozen member identity differs: " + str(p))
    if exact_inventory:
        actual = {p.relative_to(root).as_posix() for p in Path(root).rglob("*") if p.is_file() or p.is_symlink()}
        if actual != set(names):
            raise ValueError("Runtime has missing/extra files")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(bundle, source):
    protocol_path = bundle / "data/worker_cost_protocol_v001.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if (protocol["schema"] != "heads_worker_cost_protocol.v1" or protocol["arm_order"] != ORDER or
            protocol["entries"] != ENTRIES or protocol["runs_per_arm"] != 2 or
            protocol["score_atol"] != SCORE_ATOL or protocol["score_rtol"] != SCORE_RTOL or
            protocol["GT_read"] is not False or protocol["training_runs"] != 0 or
            protocol["source_payload_manifest_sha256"] != OLD_MANIFEST_SHA):
        raise ValueError("Frozen ABBA protocol differs")
    if sha(source / "PAYLOAD_MANIFEST.json") != OLD_MANIFEST_SHA:
        raise ValueError("Previous server bundle differs")
    previous_rows = json.loads((source / "PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))["files"]
    verify_rows(source, previous_rows, exact_inventory=False)
    helper_path = source / "code/public_heads_batch.py"
    if sha(helper_path) != OLD_HELPER_SHA:
        raise ValueError("Previous pure helper source differs")
    helper = load_module(helper_path, "sealed_previous_public_batch")
    old_protocol, index = helper.verify_assets(source)
    old_runtime_path = source / "version/runtime_manifest.json"
    if sha(old_runtime_path) != OLD_RUNTIME_SHA:
        raise ValueError("Previous 73-asset runtime manifest differs")
    manifest_path = bundle / "version/runtime_manifest.json"
    if sha(manifest_path) != protocol["runtime_manifest_sha256"]:
        raise ValueError("Candidate runtime manifest differs")
    rows = json.loads(manifest_path.read_text(encoding="utf-8"))["files"]
    previous = json.loads(old_runtime_path.read_text(encoding="utf-8"))["files"]
    lookup = {r["path"]: r for r in rows}
    if len(previous) != 73 or any(lookup.get(r["path"]) != r for r in previous):
        raise ValueError("One of 73 prior assets changed")
    verify_rows(bundle / "version/participant", rows)
    for name, expected in protocol["helper_source_sha256"].items():
        if sha(contained(bundle, name)) != expected:
            raise ValueError("New batch helper source differs")
    if set(protocol["helper_source_sha256"]) != {"code/worker_cost_batch.py"}:
        raise ValueError("Helper identity coverage differs")
    return protocol, old_protocol, index, helper


def read_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def inspect_head_run(folder, source_helper, index, old_protocol):
    """Rebuild a clearly labelled parent ledger from diagnostics, not a P1 run."""
    derived = folder / "audit_derived_parent_events"
    derived.mkdir(exist_ok=False)
    parents, documents = [], []
    for clip in index["clips"]:
        video = clip["video_id"]
        doc = json.loads((folder / "heads_runtime" / (video + ".json")).read_text(encoding="utf-8"))
        documents.append(doc)
        for d in doc["decisions"]:
            parents.append(dict(video_id=video, frame_id=d["native_frame"], x=d["x"], y=d["y"]))
    with (derived / "predictions.jsonl").open("x", encoding="utf-8") as f:
        for row in parents:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    save(derived / "provenance.json", {"source": "This arm's full head decision receipts", "new_P1_model_run": False,
        "not_independent_parent_evidence": True, "purpose": "Self-consistency; cross-arm parent identity is checked separately"})
    check = source_helper.validate_heads(folder, derived, index, "JOINT", old_protocol)
    check["parent_ledger_source"] = "same-arm diagnostics; no separate P1 inference"
    return documents, check


def compare_documents(reference, candidate):
    """Exact event/feature/lifecycle identity; predeclared probability tolerance."""
    if len(reference) != len(candidate):
        raise ValueError("Video document count differs")
    maximum = 0.0
    decision_count = 0
    exact_keys = ("video_id", "mode", "frames", "detector_calls", "padding_calls", "raw_observations",
                  "parent_events", "kept", "deleted", "pending", "closed", "native_pts", "observations")
    for a, b in zip(reference, candidate):
        if any(a[k] != b[k] for k in exact_keys):
            raise ValueError("Cross-arm video/raw/native identity differs: " + a["video_id"])
        if len(a["decisions"]) != len(b["decisions"]):
            raise ValueError("Cross-arm candidate count differs")
        for da, db in zip(a["decisions"], b["decisions"]):
            if {k: v for k, v in da.items() if k != "scores"} != {k: v for k, v in db.items() if k != "scores"}:
                raise ValueError("Frame/XY/deletion/feature/release identity differs")
            sa, sb = da["scores"], db["scores"]
            if set(sa) != set(sb):
                raise ValueError("Score keys differ")
            for key in sa:
                if key.endswith("_scores"):
                    if len(sa[key]) != len(sb[key]):
                        raise ValueError("Probability dimension differs")
                    for x, y in zip(sa[key], sb[key]):
                        delta = abs(x - y)
                        maximum = max(maximum, delta)
                        if not math.isfinite(x) or not math.isfinite(y) or delta > SCORE_ATOL + SCORE_RTOL * abs(x):
                            raise ValueError("Probability exceeds frozen tolerance")
                elif sa[key] != sb[key] or type(sa[key]) is not bool or type(sb[key]) is not bool:
                    raise ValueError("Boolean decision differs")
            decision_count += 1
    return dict(equivalent=True, videos=len(reference), decisions=decision_count,
                probability_max_abs_difference=maximum, score_atol=SCORE_ATOL, score_rtol=SCORE_RTOL,
                all_event_fields_flags_features_release_frames_equal=True)


def proc_identity(pid):
    try:
        folder = Path("/proc", str(pid))
        fields = (folder / "stat").read_text().rsplit(") ", 1)[1].split()
        return dict(pid=pid, state=fields[0], parent_pid=int(fields[1]), process_group=int(fields[2]),
                    proc_start_ticks=int(fields[19]), cmdline=(folder / "cmdline").read_bytes().decode("utf-8", "replace").split("\0"))
    except FileNotFoundError:
        return None


def inspect_worker_cleanup(folder, documents, status, parent_pid, worker_expected, successful_arm):
    """Runs even after failed inference; signal only a verified owned identity."""
    result = dict(worker_expected=worker_expected, normal_close_verified=False, actions=[], errors=[])
    path = folder / "heads_worker/lifecycle.json"
    if not worker_expected:
        result["normal_close_verified"] = not path.exists()
        if path.exists():
            result["errors"].append("Original arm unexpectedly created worker lifecycle")
        return result
    if not path.is_file():
        result["errors"].append("Worker lifecycle absent; may have failed before spawn")
        return result
    try:
        life = json.loads(path.read_text(encoding="utf-8"))
        result.update(lifecycle=life, lifecycle_sha256=sha(path))
        pid, ticks, token = life["pid"], life["proc_start_ticks"], life["worker_identity"]
        if type(pid) is not int or pid <= 1 or type(ticks) is not int or ticks < 0 or not isinstance(token, str) or len(token) != 32:
            raise ValueError("Invalid worker process identity")
        current = proc_identity(pid)
        result["identity_after_parent_exit"] = current
        if current and current["proc_start_ticks"] == ticks:
            # A matching PID and creation time is necessary but not sufficient:
            # only signal our inherited group and exact per-launch UUID argument.
            if (current["process_group"] != parent_pid or token not in current["cmdline"] or
                    not any(Path(arg).name == "worker.py" for arg in current["cmdline"])):
                raise ValueError("Matching start time but worker ownership cannot be verified; not signalled")
            result["errors"].append("Owned worker survived run.py exit")
            # Actual cleanup is Linux-only; numeric 9 also permits the Windows
            # pure fixture to mock this path without sending a real signal.
            for sig, label in ((signal.SIGTERM, "TERM"), (getattr(signal, "SIGKILL", 9), "KILL")):
                now = proc_identity(pid)
                if now is None or now["proc_start_ticks"] != ticks:
                    break
                os.kill(pid, sig)
                result["actions"].append(dict(signal=label, pid=pid, proc_start_ticks=ticks))
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    now = proc_identity(pid)
                    if now is None or now["proc_start_ticks"] != ticks or now["state"] == "Z":
                        break
                    time.sleep(.05)
            after = proc_identity(pid)
            result["identity_after_cleanup"] = after
            if after and after["proc_start_ticks"] == ticks and after["state"] != "Z":
                result["errors"].append("Owned worker remains active after cleanup")
        elif current:
            result["pid_reused_by_other_process_not_signalled"] = True
        if successful_arm:
            info = status["solution_info"]["heads_runtime"]["worker"]
            identity_keys = ("pid", "proc_start_ticks", "worker_identity")
            if any(info[k] != life[k] for k in identity_keys):
                raise ValueError("Prepare/close worker identity differs")
            if (info["starts"] != 1 or info["threads"] != 2 or info["cpu_only"] is not True or
                    info["synchronous"] is not True or info["parent_threads_before"] is None or
                    info["parent_threads_before"] != info["parent_threads_after"]):
                raise ValueError("Prepare worker/thread isolation contract differs")
            count, previous_forward, previous_ipc = 0, 0., 0.
            if len(documents) != 15:
                raise ValueError("Missing worker per-video receipts")
            for doc in documents:
                wr = doc["worker_receipt"]
                count += len(doc["decisions"])
                if (any(wr[k] != life[k] for k in identity_keys) or wr["requests"] != count or
                        wr["starts"] != 1 or wr["threads"] != 2 or wr["cpu_only"] is not True or
                        wr["alive"] is not True or wr["closed"] is not False or wr["exit_code"] is not None or
                        wr["parent_thread_counts"] != info["parent_threads_before"]):
                    raise ValueError("Per-video worker identity/request/thread state differs")
                forward, ipc = wr["elapsed_forward_seconds"], wr["ipc_roundtrip_seconds"]
                if not math.isfinite(forward) or not math.isfinite(ipc) or forward < previous_forward or ipc < previous_ipc:
                    raise ValueError("Invalid cumulative worker timing")
                previous_forward, previous_ipc = forward, ipc
            close = life["child_close"]
            if (life.get("closed") is not True or life["exit_code"] != 0 or life["reader_alive"] or life["writer_alive"] or
                    life["requests"] != count or not close or close["kind"] != "closed" or
                    close["pid"] != pid or close["worker_identity"] != token or close["requests"] != count or
                    not math.isfinite(close["process_cpu_seconds"]) or close["process_cpu_seconds"] < 0 or
                    not math.isfinite(life["close_seconds"]) or life["close_seconds"] < 0):
                raise ValueError("Worker did not close cleanly with full request/CPU receipt")
            result["worker_process_cpu_seconds"] = close["process_cpu_seconds"]
            result["shutdown_seconds_in_process_wall_only"] = life["close_seconds"]
            result["normal_close_verified"] = not result["errors"] and not result["actions"]
    except BaseException as error:
        result["errors"].append(f"{type(error).__name__}: {error}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bundle-root", type=Path, required=True)
    ap.add_argument("--source-bundle", type=Path, required=True)
    ap.add_argument("--engine-cache", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--execute", action="store_true")
    a = ap.parse_args()
    if a.output.exists():
        raise FileExistsError("Use a new output directory; no automatic reruns")
    a.output.mkdir(parents=True)
    output, bundle, source = a.output.resolve(), a.bundle_root.resolve(), a.source_bundle.resolve()
    started = time.perf_counter()
    report = dict(schema="heads_worker_cost_batch.v1", completed=False, execute_requested=a.execute,
                  model_runs_started=0, training_runs=0, GT_read=False, scoring_runs=0, arms=[],
                  started_at_utc=datetime.now(timezone.utc).isoformat())
    try:
        protocol, old_protocol, index, helper = verify(bundle, source)
        runtime = bundle / "version/participant"
        env = helper.clean_environment()
        commands = {arm: [sys.executable, "-B", str(runtime / "pingpang/run.py"),
            "--input", str(source / "input"), "--output", str(output / arm), "--solution", ENTRIES[arm[0]],
            "--decoder", "gpu", "--timeout-sec", "300"] for arm in ORDER}
        report.update(protocol_sha256=sha(bundle / "data/worker_cost_protocol_v001.json"),
                      runtime_manifest_sha256=protocol["runtime_manifest_sha256"], source_payload_manifest_sha256=OLD_MANIFEST_SHA)
        save(output / "plan.json", dict(commands=commands, arm_order=ORDER, no_automatic_rerun=True,
            parent_assets_unchanged=73, prior_public_inputs_unchanged=True, frames_each=2109,
            original_runner_unchanged=True, execute_requested=a.execute,
            timing=protocol["timing"], comparisons=protocol["equivalence"]))
        if not a.execute:
            report["plan_validated"] = True
            return 0
        if sys.platform != "linux":
            raise RuntimeError("GPU execution is restricted to the Linux server")
        def terminate_requested(signum, frame):
            raise KeyboardInterrupt(f"Termination signal {signum}")
        signal.signal(signal.SIGTERM, terminate_requested)
        checks = [(["nvidia-smi", "-L"], "gpu_inventory"),
                  (["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], "gpu_busy")]
        for task in ("pingpang", "basketball"):
            checks += [([sys.executable, "-B", str(runtime / task / "integrity.py"), "--verify"], task + "_integrity"),
                       ([sys.executable, "-B", str(runtime / task / "scripts/check_env.py")], task + "_environment")]
        checks += [(["ffmpeg", "-version"], "ffmpeg_version"),
            ([sys.executable, "-B", "-c", "import av,numpy,torch,tensorrt; print('av',av.__version__,'numpy',numpy.__version__,'torch',torch.__version__,'tensorrt',tensorrt.__version__)"], "versions")]
        for command, name in checks:
            result = helper.command(command, output / "checks" / (name + ".log"), 120, env, cwd=bundle)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Preflight failed: " + name)
            if name == "gpu_busy" and (output / "checks/gpu_busy.log").read_text(encoding="utf-8").strip():
                raise RuntimeError("Existing GPU compute process; no inference started")
        helper.exact(a.engine_cache / helper.ENGINE_REL, helper.ENGINE_SHA)
        for mode in ("decode", "engine"):
            command = [sys.executable, "-B", str(source / "code/public_decode_preflight.py"),
                       "--bundle-root", str(source), "--output", str(output / (mode + "_preflight")), "--mode", mode, "--execute"]
            if mode == "engine":
                command += ["--engine-cache", str(a.engine_cache.resolve())]
            result = helper.command(command, output / "checks" / (mode + "_preflight.log"),
                                    600 if mode == "decode" else 120, env, cwd=bundle)
            if result["exit_code"] or result["stop_reason"]:
                raise RuntimeError("Decode/engine preflight failed; no inference started")
            report[mode + "_preflight_process_wall_seconds"] = result["process_wall_seconds"]
        original_documents = None
        for arm in ORDER:
            verify(bundle, source)
            folder = output / arm
            cache = folder / "trt_cache" / helper.ENGINE_REL
            cache.parent.mkdir(parents=True, exist_ok=True)
            helper.exact(a.engine_cache / helper.ENGINE_REL, helper.ENGINE_SHA)
            shutil.copyfile(a.engine_cache / helper.ENGINE_REL, cache)
            helper.exact(cache, helper.ENGINE_SHA)
            receipt = dict(schema="heads_worker_cost_arm.v1", arm=arm, entrypoint=ENTRIES[arm[0]], completed=False,
                           protocol_sha256=report["protocol_sha256"], runtime_manifest_sha256=report["runtime_manifest_sha256"])
            report["model_runs_started"] += 1
            save(output / "batch_receipt.json", report)
            documents, status, result = [], {}, {}
            try:
                result = helper.command(commands[arm], folder / "console.log", 300, env, monitor_fallback=True,
                                        resource_path=folder / "resource_samples.jsonl", cwd=bundle)
                receipt.update(result)
                if result["exit_code"] or result["stop_reason"]:
                    raise RuntimeError("Arm process failed, timed out or used forbidden fallback")
                status = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))
                helper.validate_arm(status, index)
                documents, receipt["heads_validation"] = inspect_head_run(folder, helper, index, old_protocol)
                if original_documents is None:
                    original_documents = documents
                    receipt["equivalence_reference"] = True
                else:
                    receipt["equivalence_to_A1"] = compare_documents(original_documents, documents)
                    if read_lines(folder / "predictions.jsonl") != read_lines(output / "A1/predictions.jsonl"):
                        raise ValueError("Predicted event records differ from A1")
                receipt["timing"] = status["timing"]
                receipt["performance"] = status["performance"]
                receipt["solution_info"] = status["solution_info"]
                receipt["per_video_seconds"] = [{k: v for k, v in row.items() if k in
                    ("video_id", "sec", "decode_sec", "solution_sec", "write_sec", "fps")} for row in status["videos"]]
                receipt["head_seconds_including_thread_or_ipc"] = sum(d["head_seconds_including_thread_context"] for d in documents)
                receipt["feature_seconds"] = sum(d["feature_seconds"] for d in documents)
                receipt["worker_receipts"] = [d.get("worker_receipt") for d in documents]
                verify(bundle, source)
                helper.exact(cache, helper.ENGINE_SHA)
                receipt["completed"] = True
            except BaseException as error:
                receipt["error"] = f"{type(error).__name__}: {error}"
                raise
            finally:
                cleanup = inspect_worker_cleanup(folder, documents, status, result.get("pid"), arm[0] == "B", receipt["completed"])
                receipt["worker_cleanup"] = cleanup
                cleanup_failed = receipt["completed"] and not cleanup["normal_close_verified"]
                if cleanup_failed:
                    receipt["completed"] = False
                    receipt["error"] = "Worker lifecycle/cleanup gate failed: " + str(cleanup["errors"])
                for name in ("predictions.jsonl", "run_status.json"):
                    if (folder / name).is_file():
                        receipt[name + "_sha256"] = sha(folder / name)
                save(folder / "arm_receipt.json", receipt)
                report["arms"].append(dict(arm=arm, completed=receipt["completed"], receipt_sha256=sha(folder / "arm_receipt.json")))
                save(output / "batch_receipt.json", report)
                if cleanup_failed:
                    raise RuntimeError(receipt["error"])
        report["completed"] = True
        return 0
    except BaseException as error:
        report.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_at_utc=datetime.now(timezone.utc).isoformat(), batch_wall_seconds=time.perf_counter() - started)
        save(output / "batch_receipt.json", report)


if __name__ == "__main__":
    raise SystemExit(main())
