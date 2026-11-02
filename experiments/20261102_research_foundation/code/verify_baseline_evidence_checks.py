"""Synthetic transport attacks and completed/failed artifact checks; no models."""
import argparse
import hashlib
import json
from pathlib import Path
import stat
import warnings
import zipfile

import verify_baseline_evidence as v


def blob(value):
    return (json.dumps(value, sort_keys=True) + "\n").encode()


def build(base, payload, *, duplicate=None, symlink=None, extra=None, wrong_hash=False, crc_damage=False):
    base.mkdir()
    archive, receipt = base / "evidence.zip", base / "evidence_receipt.json"
    rows = [{"path": k, "bytes": len(b), "sha256": hashlib.sha256(b).hexdigest()} for k, b in payload.items()]
    if wrong_hash:
        rows[0]["sha256"] = "0" * 64
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as z:
            for name, value in payload.items():
                if name == symlink:
                    info = zipfile.ZipInfo(name)
                    info.create_system = 3
                    info.external_attr = (stat.S_IFLNK | 0o777) << 16
                    z.writestr(info, value)
                else:
                    z.writestr(name, value)
            z.writestr("EVIDENCE_MANIFEST.json", blob({"files": rows}))
            if duplicate:
                z.writestr(duplicate, payload[duplicate])
            if extra:
                z.writestr(extra, b"unexpected")
    if crc_damage:
        raw = archive.read_bytes()
        assert raw.count(b"UNIQUE_CRC_PAYLOAD") == 1
        archive.write_bytes(raw.replace(b"UNIQUE_CRC_PAYLOAD", b"UNIQUE_CRC_PAYLOAX"))
    v.save(receipt, dict(archive="evidence.zip", sha256=v.sha(archive), members_verified=len(rows), crc_verified=True, files=rows))
    return archive, receipt


def run(output, index, runtime):
    output, index, runtime = map(Path, (output, index, runtime))
    output.mkdir(parents=True, exist_ok=False)
    checks = []
    failed = {"batch_status.json": blob(dict(status="failed_preserved", exit_code=1, completed=False, model_runs=1)), "exit_code.txt": b"1\n"}
    archive, receipt = build(output / "failed_valid", failed)
    dst = output / "failed_extracted"
    transport = v.verify_archive(archive, receipt, dst)
    result = v.verify_completed_batch(dst, index, runtime)
    assert transport["all_member_crcs_and_sha256_verified"] and result["batch_accepted"] is False
    checks.append("Valid failed evidence collected without promotion")
    try:
        v.verify_archive(archive, receipt, dst)
    except FileExistsError:
        checks.append("Existing output refused")
    else:
        raise AssertionError("Existing output accepted")
    attacks = [
        ("parent_path", {"../escape.txt": b"x"}, {}),
        ("absolute_path", {"/escape.txt": b"x"}, {}),
        ("windows_ads", {"file.txt:secret": b"x"}, {}),
        ("symlink", {"link": b"target"}, {"symlink": "link"}),
        ("duplicate", {"one.txt": b"x"}, {"duplicate": "one.txt"}),
        ("case_collision", {"A.txt": b"x", "a.txt": b"x"}, {}),
        ("unmanifested", {"one.txt": b"x"}, {"extra": "extra.txt"}),
        ("member_sha", {"one.txt": b"x"}, {"wrong_hash": True}),
        ("crc_corrupt", {"one.txt": b"UNIQUE_CRC_PAYLOAD"}, {"crc_damage": True}),
    ]
    for name, payload, opts in attacks:
        a, r = build(output / name, payload, **opts)
        target = output / (name + "_extracted")
        try:
            v.verify_archive(a, r, target)
        except (ValueError, zipfile.BadZipFile):
            assert not target.exists()
            checks.append(name + " rejected before extraction")
        else:
            raise AssertionError("Attack accepted: " + name)
    a, r = build(output / "external_sha", {"one.txt": b"x"})
    ext = v.load(r)
    ext["sha256"] = "0" * 64
    r.write_bytes(blob(ext))
    try:
        v.verify_archive(a, r, output / "external_sha_extracted")
    except ValueError:
        checks.append("External SHA mismatch rejected")
    else:
        raise AssertionError("External SHA mismatch accepted")
    try:
        v.parse('{"x":1,"x":2}')
    except ValueError:
        checks.append("Ambiguous JSON keys rejected")
    else:
        raise AssertionError("Ambiguous JSON accepted")
    malformed = [
        ("numeric_overflow", lambda: v.parse('{"x":1e999}')),
        ("prediction_missing_xy", lambda: v.validate_prediction({"video_id": "a", "frame_id": 0}, {"a": {"frame_count": 1, "width": 10, "height": 10}})),
        ("prediction_boolean_coordinate", lambda: v.validate_prediction({"video_id": "a", "frame_id": 0, "x": True, "y": 0}, {"a": {"frame_count": 1, "width": 10, "height": 10}})),
        ("prediction_outside_frame", lambda: v.validate_prediction({"video_id": "a", "frame_id": 0, "x": 10, "y": 0}, {"a": {"frame_count": 1, "width": 10, "height": 10}})),
        ("raw_missing_detection", lambda: v.validate_raw_detection({"video_id": "a", "input_frame_id": 0, "width": 10, "height": 10})),
        ("raw_wrong_detection_type", lambda: v.validate_raw_detection({"video_id": "a", "input_frame_id": 0, "width": 10, "height": 10, "detection": []})),
        ("raw_nonfinite_coordinate", lambda: v.validate_raw_detection({"video_id": "a", "input_frame_id": 0, "width": 10, "height": 10, "detection": {"x": float("inf"), "y": 0, "conf": 0.8}})),
        ("raw_boolean_confidence", lambda: v.validate_raw_detection({"video_id": "a", "input_frame_id": 0, "width": 10, "height": 10, "detection": {"x": 0, "y": 0, "conf": True}})),
        ("raw_confidence_outside_contract", lambda: v.validate_raw_detection({"video_id": "a", "input_frame_id": 0, "width": 10, "height": 10, "detection": {"x": 0, "y": 0, "conf": 1.1}})),
    ]
    for name, fn in malformed:
        try:
            fn()
        except ValueError:
            checks.append(name + " rejected")
        else:
            raise AssertionError("Malformed data accepted: " + name)

    # Full 121 metadata shape, but all detections/outputs are synthetic.
    clips = v.load(index)["clips"]
    raw = [dict(video_id=None, input_frame_id=0, width=512, height=288, detection=None)]
    for c in clips:
        raw.extend(dict(video_id=c["clip_id"], input_frame_id=i, width=c["width"], height=c["height"], detection=None) for i in range(c["frame_count"]))
    raw_bytes = b"".join(blob(r) for r in raw)
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    calls = {"__prepare_warmup__": 1, **{c["clip_id"]: c["frame_count"] for c in clips}}
    pts = {c["clip_id"]: dict(native_pts_count=c["frame_count"], video_pts_index_count=c["frame_count"], sources=["actual_video_pts_pyav"], fps_estimation_used=False) for c in clips}
    engine = dict(path="synthetic.engine", sha256="1" * 64, bytes=1)
    batch = dict(status="cpu_decode_gpu_model_acceptance_complete", exit_code=0, completed=True,
        execute_requested=True, profile="native121", model_runs=2, training_runs=0, labels_read=False,
        runner_sha256=v.RUNNER_SHA, probe_sha256=v.PROBE_SHA,
        asset_verification=dict(runtime_manifest_sha256=v.RUNTIME_SHA, runtime_files=54,
            native_index_sha256=v.INDEX_SHA, input_manifest_sha256=v.INPUT_SHA, videos=121,
            frames_each_arm=19778, all_input_video_sha256_verified=True),
        arms=[], raw_ball_stream_identical=True, frozen_shared_engine=[engine])
    payload = {"exit_code.txt": b"0\n", "native_media_preflight.json": blob(dict(rows=[dict(video_id=c["clip_id"], frames=c["frame_count"], width=c["width"], height=c["height"], native_pts_match=True, first_pts=c["pts_seconds"][0], last_pts=c["pts_seconds"][-1]) for c in clips]))}
    for name in ("S0", "S1"):
        probe = dict(launcher_sha256=v.PROBE_SHA, raw_ball_sha256=raw_sha, official_run_exit=0, calls=calls, native_time_receipts=pts)
        status = dict(status="ok", validation=dict(n_errors=0), videos=[dict(video_id=c["clip_id"], status="ok", frames=c["frame_count"], cpu_fallback=False, predictions=0) for c in clips], solution_info=dict(backend="tensorrt_cached"), timing=dict(engine_build_sec=0))
        batch["arms"].append(dict(name=name, exit_code=0, predictions_sha256=hashlib.sha256(b"").hexdigest(), probe=probe))
        payload.update({f"{name}/exit_code.txt": b"0\n", f"{name}/predictions.jsonl": b"", f"{name}/probe_raw_ball.jsonl": raw_bytes, f"{name}/probe_summary.json": blob(probe), f"{name}/run_status.json": blob(status)})
    payload["batch_status.json"] = blob(batch)
    a, r = build(output / "complete_synthetic", payload)
    dst = output / "complete_extracted"
    v.verify_archive(a, r, dst)
    final = dict(checked_after_batch=True, batch_status_sha256=v.sha(dst / "batch_status.json"), runtime_manifest_sha256=v.RUNTIME_SHA, runtime_files=54, files=v.load(runtime)["files"], engines=[dict(arm=name, **engine) for name in ("S0", "S1")])
    final_path = output / "synthetic_final_assets.json"
    v.save(final_path, final)
    result = v.verify_completed_batch(dst, index, runtime, final_path)
    assert result["batch_accepted"] is True and result["raw_ball_stream_identical_locally_recomputed"] is True
    checks.append("Complete synthetic121 artifacts independently recomputed")
    for name in ("missing_final_receipt", "changed_final_runtime", "changed_final_engine", "wrong_final_batch"):
        changed = json.loads(json.dumps(final))
        final_arg = None
        if name == "changed_final_runtime":
            changed["files"][0]["sha256"] = "0" * 64
        elif name == "changed_final_engine":
            changed["engines"][0]["sha256"] = "0" * 64
        elif name == "wrong_final_batch":
            changed["batch_status_sha256"] = "0" * 64
        if name != "missing_final_receipt":
            final_arg = output / (name + ".json")
            v.save(final_arg, changed)
        try:
            v.verify_completed_batch(dst, index, runtime, final_arg)
        except ValueError:
            checks.append(name + " rejected")
        else:
            raise AssertionError("Final identity failure accepted: " + name)
    missing = dst / "S1/probe_raw_ball.jsonl"
    missing.rename(dst / "S1/raw_hidden_for_test.bin")
    try:
        v.verify_completed_batch(dst, index, runtime, final_path)
    except ValueError as exc:
        assert "Raw detector file missing" in str(exc)
        checks.append("Missing raw detector payload cannot pass on summary alone")
    else:
        raise AssertionError("Missing raw accepted")
    report = dict(status="passed", synthetic_only=True, checks=checks, count=len(checks),
                  verifier_sha256=v.sha(v.__file__), checker_sha256=v.sha(__file__),
                  model_inference_runs=0, protected_payloads_read=0)
    v.save(output / "receipt.json", report)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--native-index", required=True)
    p.add_argument("--runtime-manifest", required=True)
    a = p.parse_args()
    run(a.output, a.native_index, a.runtime_manifest)
