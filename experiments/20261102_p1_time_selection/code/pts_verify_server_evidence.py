"""Independently verify the fixed PTS ABBA batch, never promote failed evidence.

The safe JSON/path/numeric helpers come from the SHA-pinned stage1 verifier.
Archive checks below retain its guards, adapted to the new receipt schema.
No scoring, raw training labels, protected video content, SSH, or GPU work.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import math
from pathlib import Path, PurePosixPath
import stat
import sys
import zipfile

HERE = Path(__file__).resolve().parents[1]
FOUNDATION = HERE.parent / "20261102_research_foundation"
HELPER = FOUNDATION / "code/verify_baseline_evidence.py"
HELPER_SHA = "83938441785426884a5d7d89b72afd23e4752520be32476d8ceeb39052daa2be"
if hashlib.sha256(HELPER.read_bytes()).hexdigest() != HELPER_SHA:
    raise ValueError("Frozen evidence helper changed")
spec = importlib.util.spec_from_file_location("_frozen_stage1_evidence", HELPER)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
sha, load, save, parse = base.sha, base.load, base.save, base.parse
manifest_rows, safe_name = base.manifest_rows, base.safe_name

ORDER = ["A1", "B1", "B2", "A2"]
PROTOCOL_SHA = "cfed1fe389ed71cc9e4e0a3e886e86d3380a8efbd154e120c2b048432af129bb"
RUNTIME_SHA = "74d465cc083efbecc7ac9715468b00592db7c42533bba9cb301ad8b997e19962"
RUNNER_SHA = "0a13fadd9c1657b84ccd94280dc9f7f396f6c50091440e736022b2e4090e2dfb"
ENGINE_SHA = "ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a"
ENGINE_REL = "8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine"
ENGINE_BYTES = 5118852
BALL_SHA = "a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def exact(path, expected):
    require(base.HEX.fullmatch(expected or "") is not None and sha(path) == expected,
            "SHA mismatch: " + str(path))


def number(value, label, positive=False):
    require(base.finite_number(value) and (value > 0 if positive else value >= 0),
            "Invalid numeric measurement: " + label)
    return value


def same_number(actual, expected, label, atol=1e-8):
    number(actual, label)
    require(math.isclose(actual, expected, rel_tol=1e-10, abs_tol=atol), label + " disagrees")


def verify_archive(archive, receipt, output, expected_sha):
    """Derived from the pinned stage1 verifier; new receipt uses members=N+1."""
    archive, receipt, output = map(Path, (archive, receipt, output))
    require(not output.exists(), "Extraction target must be new")
    exact(archive, expected_sha)
    external = load(receipt)
    require(external.get("sha256") == expected_sha, "Out-of-band and receipt archive SHA disagree")
    declared = manifest_rows(external["files"])
    require(type(external.get("members")) is int and external["members"] == len(declared)+1,
            "External member count incomplete")
    require("EVIDENCE_MANIFEST.json" not in declared, "Manifest self-reference forbidden")
    require(sum(r["bytes"] for r in declared.values()) <= 512*1024*1024, "Evidence exceeds 512MiB")
    with zipfile.ZipFile(archive) as z:
        names, insensitive = set(), set()
        for info in z.infolist():
            name = safe_name(info.filename)
            require(name not in names and name.casefold() not in insensitive, "Duplicate/case-colliding ZIP member")
            kind = stat.S_IFMT(info.external_attr >> 16)
            require(not info.is_dir() and kind in (0, stat.S_IFREG) and not info.flag_bits & 1,
                    "Symlink, special, directory, or encrypted ZIP member")
            names.add(name)
            insensitive.add(name.casefold())
        require(names == set(declared) | {"EVIDENCE_MANIFEST.json"}, "ZIP and external member sets differ")
        require(z.getinfo("EVIDENCE_MANIFEST.json").file_size <= 2*1024*1024, "Unbounded internal manifest")
        require(manifest_rows(parse(z.read("EVIDENCE_MANIFEST.json"))["files"]) == declared,
                "Internal/external manifests differ")
        for name, row in declared.items():
            require(z.getinfo(name).file_size == row["bytes"], "ZIP size mismatch")
            h, size = hashlib.sha256(), 0
            with z.open(name) as stream:
                for chunk in iter(lambda: stream.read(1024*1024), b""):
                    h.update(chunk)
                    size += len(chunk)
            require(size == row["bytes"] and h.hexdigest() == row["sha256"], "ZIP member hash mismatch")
        # Read-to-EOF above validates actual CRCs. Write only after every guard.
        output.mkdir(parents=True, exist_ok=False)
        for name in names:
            target = output.joinpath(*PurePosixPath(name).parts)
            target.resolve().relative_to(output.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as dst, z.open(name) as src:
                for chunk in iter(lambda: src.read(1024*1024), b""):
                    dst.write(chunk)
        for name, row in declared.items():
            exact(output/name, row["sha256"])
    return {"archive_sha256": expected_sha, "receipt_sha256": sha(receipt),
            "payload_members": len(declared), "zip_members": len(names),
            "all_member_crcs_and_sha256_verified": True, "extracted_sha256_verified": True}


def option(command, flag):
    require(isinstance(command, list) and command.count(flag) == 1, "Missing/duplicate command option " + flag)
    pos = command.index(flag)
    require(pos+1 < len(command), "Missing command value " + flag)
    return command[pos+1]


def check_pts_receipt(receipt, clip, candidate=False, preflight=False):
    consumed = 1 if preflight else clip["frame_count"]
    require(receipt.get("native_pts_count") == consumed and type(receipt.get("native_pts_count")) is int,
            "PTS consumed-frame count differs")
    require(receipt.get("video_pts_index_count") == clip["frame_count"] and
            receipt.get("sources") == ["actual_video_pts_pyav"] and receipt.get("fps_estimation_used") is False,
            "PTS indexed-frame/source contract differs")
    number(receipt.get("pts_index_seconds"), "PTS indexing seconds")
    if candidate:
        require(receipt.get("pts_parallel_used") is True and receipt.get("pts_parallel_threads_requested") == 2 and
                receipt.get("pts_parallel_fallback") is None, "AUTO2 path/fallback contract differs")
        same_number(receipt.get("pts_parallel_attempt_seconds"), receipt["pts_index_seconds"], "AUTO2 index timing")


def verify_preflights(folder, batch, expected, protocol):
    checks = batch.get("preflight", [])
    require(len(checks) == 7, "Expected GPU, two task environment/integrity and engine-load checks")
    plan = load(folder/"plan.json")
    arm_command = plan["commands"]["A1"]
    project = PurePosixPath(option(arm_command,"--project"))
    code = PurePosixPath(next(v for v in arm_command if str(v).endswith("/pts_inference_probe.py"))).parent
    check_commands = [["nvidia-smi","-L"],
                      ["nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader"]]
    for task in ("pingpang","basketball"):
        check_commands += [[arm_command[0],"-B",str(project.parent/task/"integrity.py"),"--verify"],
                           [arm_command[0],"-B",str(project.parent/task/"scripts/check_env.py")]]
    check_commands.append([arm_command[0],"-B",str(code/"pts_engine_preflight.py"),"--project",str(project),
                           "--cache",str(PurePosixPath(plan["engine_source"]).parents[2])])
    for i, check in enumerate(checks):
        require(check.get("exit_code") == 0 and check.get("log") == f"preflight_{i:02d}.log", "Preflight failed/missing")
        require(check.get("command") == check_commands[i], "Actual preflight command differs from required check")
        text = (folder/check["log"]).read_text(encoding="utf-8")
        require(parse(text.splitlines()[0])["command"] == check["command"], "Preflight logged command differs")
    gpu_lines = (folder/checks[1]["log"]).read_text(encoding="utf-8").splitlines()[1:]
    require(not any(line.strip() for line in gpu_lines), "GPU was occupied at preflight")
    engine_lines = (folder/checks[-1]["log"]).read_text(encoding="utf-8").splitlines()
    engine_result = None
    for line in engine_lines[1:]:
        if line.startswith("{"):
            row = parse(line)
            if "load_successful" in row:
                engine_result = row
    require(engine_result is not None and engine_result.get("load_successful") is True and
            engine_result.get("model_inference_calls") == 0 and engine_result.get("engine_builds") == 0,
            "Direct engine-load preflight incomplete")
    require(engine_result.get("input_shape") == [1,9,288,512], "Unexpected frozen model input shape")
    rows = load(folder/"native_media_preflight.json")["rows"]
    require(len(rows) == len(expected) and {r["video_id"] for r in rows} == set(expected), "Native media preflight incomplete")
    for row in rows:
        clip = expected[row["video_id"]]
        require(row.get("native_pts_match") is True and row.get("frames") == clip["frame_count"] and
                row.get("width") == clip["width"] and row.get("height") == clip["height"], "Native media identity differs")
        require(row.get("source_gaps") == clip["source_pts_gaps"], "Native PTS gap identity differs")
        same_number(row.get("first_pts"), clip["pts_seconds"][0], "Native first PTS", 1e-9)
        same_number(row.get("last_pts"), clip["pts_seconds"][-1], "Native last PTS", 1e-9)
    candidate = load(folder/"candidate_pts_preflight.json")
    require(candidate.get("model_runs") == 0 and candidate.get("frames") == 19778, "Candidate preflight scope differs")
    rows = candidate["videos"]
    require(len(rows) == len(expected) and {r["video_id"] for r in rows} == set(expected), "Candidate PTS preflight incomplete")
    for row in rows:
        clip = expected[row["video_id"]]
        require(row.get("all_pts_exact") is True and row.get("frame_count") == clip["frame_count"], "Candidate PTS preflight differs")
        check_pts_receipt(row["receipt"], clip, candidate=True, preflight=True)
    return {"required_checks": 7, "native_media_videos": 121, "candidate_exact_pts_videos": 121,
            "candidate_preflight_pts_scope": "server attestation of decoded-frame PTS equality; file stores receipts, not all PTS values"}


def verify_arm(folder, arm, index, protocol):
    name = arm["name"]
    expected = {c["clip_id"]: c for c in index}
    path = folder/name
    require(arm.get("status") == "finished" and arm.get("exit_code") == 0 and
            (path/"exit_code.txt").read_text().strip() == "0", "Arm exit/status failed")
    command = arm["command"]
    require(option(command,"--solution") == ("participant.p1_entry:Solution" if name.startswith("A") else "participant.p1_pts_parallel:Solution") and
            option(command,"--decoder") == "cpu", "Wrong solution or decoder")
    require(any(str(v).endswith("/pts_inference_probe.py") for v in command), "Strict fixed-engine harness absent")
    require(parse((path/"console.log").read_text(encoding="utf-8").splitlines()[0])["command"] == command,
            "Arm console command differs")
    status, probe = load(path/"run_status.json"), load(path/"probe_summary.json")
    rows = status.get("videos", [])
    require(status.get("status") == "ok" and status.get("validation",{}).get("n_errors") == 0 and
            len(rows) == 121 and {r["video_id"] for r in rows} == set(expected), "Run status incomplete")
    counts = {}
    for row in rows:
        require(row.get("status") == "ok" and row.get("frames") == expected[row["video_id"]]["frame_count"] and
                not row.get("cpu_fallback"), "Run has incomplete frames or fallback")
        require(type(row["predictions"]) is int and row["predictions"] >= 0, "Invalid prediction count")
        counts[row["video_id"]] = row["predictions"]
        for key in ("decode_sec","solution_sec","write_sec"):
            number(row[key], key)
    require(status.get("solution_info",{}).get("backend") == "tensorrt_cached" and
            status["solution_info"].get("ball_sha256") == BALL_SHA, "Wrong model/backend")
    timing = status["timing"]
    for key in ("prepare_sec","engine_build_sec","infer_sec","total_sec"):
        number(timing[key], key, positive=key in ("infer_sec","total_sec"))
    require(timing["engine_build_sec"] == 0, "Unexpected engine build")
    require(abs(timing["total_sec"]-timing["prepare_sec"]-timing["infer_sec"]) <= .16,
            "Rounded preparation/inference/total timing inconsistent")
    performance = status["performance"]
    require(performance["total_frames"] == 19778, "Performance frame count differs")
    same_number(performance["infer_sec"], timing["infer_sec"], "Performance inference time")
    # Runner publishes rounded seconds and FPS separately.
    fps = number(performance["infer_fps"],"inference FPS", True)
    rounded_lower = 19778/(timing["infer_sec"]+.05)-.051
    rounded_upper = 19778/max(timing["infer_sec"]-.05,1e-10)+.051
    require(rounded_lower <= fps <= rounded_upper,
            "Rounded FPS inconsistent with frames/time")
    require(probe == arm.get("probe") and probe.get("launcher_sha256") == protocol["support_sha256"]["baseline_inference_probe.py"] and
            probe.get("official_run_exit") == 0, "Embedded probe/source/exit differs")
    pred_path, raw_path = path/"predictions.jsonl", path/"probe_raw_ball.jsonl"
    pred_sha, raw_sha = sha(pred_path), sha(raw_path)
    require(pred_sha == arm["predictions_sha256"] and raw_sha == probe["raw_ball_sha256"], "Predictions/raw source SHA differs")
    observed_predictions = Counter()
    previous = {}
    for _, row in base.jsonlines(pred_path):
        vid = base.validate_prediction(row, expected)
        require(row["frame_id"] > previous.get(vid,-1), "Duplicate or out-of-order event frame")
        previous[vid] = row["frame_id"]
        observed_predictions[vid] += 1
    require({vid: observed_predictions[vid] for vid in expected} == counts, "Actual prediction counts differ")
    desired = [(None,0,512,288)]
    for clip in index:
        desired.extend((clip["clip_id"],i,clip["width"],clip["height"]) for i in range(clip["frame_count"]))
    observed_calls, total = Counter(), 0
    for line, row in base.jsonlines(raw_path):
        require(line <= len(desired), "Extra raw detector call")
        base.validate_raw_detection(row)
        fields = ("video_id","input_frame_id","width","height")
        require(tuple(row.get(k) for k in fields) == desired[line-1] and
                all(type(row.get(k)) is int for k in fields[1:]), "Raw detector identity/order differs")
        observed_calls[row["video_id"] or "__prepare_warmup__"] += 1
        total += 1
    expected_calls = {"__prepare_warmup__":1, **{v:c["frame_count"] for v,c in expected.items()}}
    require(total == 19779 and dict(observed_calls) == expected_calls and probe["calls"] == expected_calls,
            "Actual raw detector coverage incomplete")
    require(set(probe["native_time_receipts"]) == set(expected), "Missing/extra native-PTS receipt")
    for vid, clip in expected.items():
        check_pts_receipt(probe["native_time_receipts"][vid], clip, candidate=name.startswith("B"))
    pts_seconds = sum(r["pts_index_seconds"] for r in probe["native_time_receipts"].values())
    same_number(probe.get("pts_index_seconds_sum"), pts_seconds, "PTS index sum")
    number(probe.get("logging_overhead_seconds"), "Probe logging overhead")
    totals = status["totals"]
    require(totals == {"videos":121,"ok":121,"failed":0,"skipped":0,"cpu_fallback":0,
                       "frames":19778,"predictions":sum(counts.values())}, "Runner totals disagree")
    require(status["validation"]["n_lines"] == sum(counts.values()), "Schema-validation line count differs")
    derived = {"timing":timing,"performance":performance,
               "sum_decode_sec":sum(r["decode_sec"] for r in rows),
               "sum_solution_sec":sum(r["solution_sec"] for r in rows),
               "sum_write_sec":sum(r["write_sec"] for r in rows),
               "model_backend":"tensorrt_cached","frames":19778,"predictions":sum(counts.values())}
    recorded = arm.get("verified")
    require(isinstance(recorded, dict) and set(recorded) == set(derived), "Embedded arm summary fields differ")
    for key, value in derived.items():
        if key in ("sum_decode_sec", "sum_solution_sec", "sum_write_sec"):
            # Python 3.12+ changed sum(float) accuracy. These three values are
            # sums of 121 rounded durations, not model numerics or event data.
            number(recorded[key], key)
            require(math.isclose(recorded[key], value, rel_tol=0, abs_tol=1e-9),
                    "Embedded duration sum differs: " + key)
        else:
            require(recorded[key] == value, "Embedded arm summary differs: " + key)
    return {"arm":name,"videos":121,"frames":19778,"raw_calls_including_warmup":total,
            "predictions":sum(counts.values()),"predictions_sha256":pred_sha,"raw_ball_sha256":raw_sha,
            "prepare_sec":timing["prepare_sec"],"infer_sec":timing["infer_sec"],"total_sec":timing["total_sec"],
            "engine_build_sec":0,"diagnostic_infer_fps":performance["infer_fps"],
            "pts_index_seconds":pts_seconds,"probe_logging_seconds":probe["logging_overhead_seconds"],
            "process_wall_seconds":number(arm["wall_seconds"],"process wall",True),
            "sum_decode_sec":derived["sum_decode_sec"],"sum_solution_sec":derived["sum_solution_sec"]}


def verify_completed_batch(folder, index_path, runtime_manifest, protocol_path, final_assets, final_sha):
    folder, index_path, runtime_manifest, protocol_path, final_assets = map(Path,(folder,index_path,runtime_manifest,protocol_path,final_assets))
    batch = load(folder/"batch_status.json")
    rc = int((folder/"exit_code.txt").read_text().strip())
    require(batch.get("exit_code") == rc, "Batch exit receipts disagree")
    exact(final_assets, final_sha)
    final = load(final_assets)
    require(final.get("checked_after_batch") is True and final.get("batch_status_sha256") == sha(folder/"batch_status.json"),
            "Post-run attestation not bound to collected batch")
    if batch.get("status") == "failed_preserved" and rc != 0 and batch.get("completed") is not True:
        return {"batch_status":"failed_preserved","batch_accepted":False,"model_runs_reported":batch.get("model_runs"),
                "failure":batch.get("error"),"interpretation":"Transport-valid failed evidence; no equivalence/speed acceptance"}
    require(rc == 0 and batch.get("status") == "diagnostic_abba_complete" and batch.get("completed") is True and
            batch.get("execute_requested") is True and batch.get("model_runs") == 4 and batch.get("training_runs") == 0 and
            batch.get("labels_read") is False and batch.get("arm_order") == ORDER and
            [a["name"] for a in batch["arms"]] == ORDER, "Not the completed frozen four-arm execution")
    exact(protocol_path, PROTOCOL_SHA)
    exact(runtime_manifest, RUNTIME_SHA)
    protocol = load(protocol_path)
    exact(index_path, protocol["native_index_sha256"])
    require(batch.get("protocol_sha256") == PROTOCOL_SHA and batch.get("runner_sha256") == RUNNER_SHA,
            "Executed runner/protocol identity differs")
    index = load(index_path)["clips"]
    expected = {c["clip_id"]:c for c in index}
    require(len(index) == len(expected) == 121 and sum(c["frame_count"] for c in index) == 19778,
            "Wrong sealed native121 profile")
    require(batch.get("official_gpu_decode_acceptance") is False and batch.get("decoder") == "unchanged official CPU/PyAV",
            "Decoder scope changed")
    plan = load(folder/"plan.json")
    require(plan["protocol"] == protocol and plan["engine_sha256"] == ENGINE_SHA and
            plan["cold_engine_build_permitted"] is False and plan["model_work_requires_execute"] is True,
            "Executed plan disagrees with frozen protocol")
    for arm in batch["arms"]:
        require(plan["commands"][arm["name"]] == arm["command"], "Plan/actual arm command differs")
    preflights = verify_preflights(folder,batch,expected,protocol)
    checks = [verify_arm(folder, arm, index, protocol) for arm in batch["arms"]]
    require(len({a["raw_ball_sha256"] for a in checks}) == 1 and batch.get("raw_ball_stream_identical") is True,
            "ABBA raw detector streams differ")
    require(len({a["predictions_sha256"] for a in checks}) == 1 and batch.get("predictions_identical") is True,
            "ABBA predictions differ")
    require(final.get("runtime_manifest_sha256") == RUNTIME_SHA and final.get("runtime_files") == 57,
            "Final runtime identity differs")
    frozen_rows = manifest_rows(load(runtime_manifest)["files"])
    require(len(frozen_rows) == 57 and manifest_rows(final["files"]) == frozen_rows, "Post-run 57 runtime hashes differ")
    actual_paths = final.get("actual_runtime_paths")
    require(isinstance(actual_paths,list) and len(actual_paths) == 57 and set(actual_paths) == set(frozen_rows),
            "Actual post-run runtime file inventory differs from sealed57")
    engines = final.get("engines", [])
    require(len(engines) == 4 and {e["arm"] for e in engines} == set(ORDER), "Missing or duplicate final engine")
    for engine in engines:
        require(engine.get("path") == ENGINE_REL and engine.get("sha256") == ENGINE_SHA and engine.get("bytes") == ENGINE_BYTES,
                "Post-run engine differs")
    means = {side:sum(a["infer_sec"] for a in checks if a["arm"].startswith(side))/2 for side in "AB"}
    for side in "AB":
        same_number(batch["infer_mean_seconds"][side], means[side], "ABBA mean " + side)
    reduction = 1-means["B"]/means["A"]
    require(base.finite_number(batch.get("measured_infer_reduction_fraction")) and
            math.isclose(batch["measured_infer_reduction_fraction"],reduction,abs_tol=1e-10), "ABBA reduction differs")
    return {"batch_accepted":True,"batch_status":batch["status"],"arms":checks,"preflights":preflights,
            "all_raw_streams_and_predictions_locally_rechecked_equal":True,"runtime_assets_matched":57,
            "four_engine_sha256":ENGINE_SHA,"infer_mean_seconds":means,"infer_reduction_percent":100*reduction,
            "pts_index_mean_seconds":{side:sum(a["pts_index_seconds"] for a in checks if a["arm"].startswith(side))/2 for side in "AB"},
            "opposite_order_pairs":[{"pair":["A1","B1"],"candidate_minus_baseline_infer_sec":checks[1]["infer_sec"]-checks[0]["infer_sec"]},
                                    {"pair":["B2","A2"],"candidate_minus_baseline_infer_sec":checks[2]["infer_sec"]-checks[3]["infer_sec"]}],
            "reference_stage1_raw_stream_same":checks[0]["raw_ball_sha256"] == "24921f813a3b376a937e9d83775fa88798947cd55083f5167caf5bd8e58cad9f",
            "reference_stage1_predictions_same":checks[0]["predictions_sha256"] == "f86e186a655086a0fa43776b0b27fe2b11e13d44b2068c28f6b5fc069048cf56",
            "whole_batch_wall_seconds":number(batch["whole_batch_wall_seconds"],"batch wall",True),
            "limits":["Same logging-instrumented CPU decoder plus GPU model diagnostic ABBA; not official GPU-decode FPS or clean uninstrumented speed.",
                      "Runtime/engine post-run hashes and target-environment PTS equality are server attestations bound to verified local identities; engine bytes are not downloaded.",
                      "No full precision/F1, XY scoring, training, protected-label reading or independent-generalization claim.",
                      "CPU/GPU peak resources and cumulative CPU seconds were not measured by this frozen server probe."]}


def main():
    parser = argparse.ArgumentParser()
    for key in ("archive","receipt","extract-to","report","final-assets","expected-archive-sha256","expected-final-assets-sha256"):
        parser.add_argument("--"+key, required=True)
    parser.add_argument("--native-index", default=str(FOUNDATION/"cache/native121/native_index.json"))
    parser.add_argument("--runtime-manifest", default=str(HERE/"versions/pts_v001/runtime_manifest.json"))
    parser.add_argument("--protocol", default=str(HERE/"data/pts_server_protocol_v002.json"))
    a = parser.parse_args()
    require(not Path(a.report).exists(), "Report must be new")
    report = {"created_utc":datetime.now(timezone.utc).isoformat(),"argv":sys.argv,
              "verifier_sha256":sha(__file__),"helper_sha256":HELPER_SHA,
              "archive_verified":False,"batch_accepted":False}
    try:
        report["transport"] = verify_archive(a.archive,a.receipt,a.extract_to,a.expected_archive_sha256)
        report["archive_verified"] = True
        report["final_assets_sha256"] = a.expected_final_assets_sha256
        report["batch"] = verify_completed_batch(a.extract_to,a.native_index,a.runtime_manifest,a.protocol,a.final_assets,a.expected_final_assets_sha256)
        report["batch_accepted"] = report["batch"]["batch_accepted"]
        report["status"] = "verified_completed_batch" if report["batch_accepted"] else "verified_failure_evidence"
        rc = 0
    except Exception as exc:
        report.update(status="verification_failed",error_type=type(exc).__name__,error=str(exc))
        rc = 1
    report["exit_code"] = rc
    save(a.report,report)
    print(base.json.dumps({k:report.get(k) for k in ("status","archive_verified","batch_accepted","error")},ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
