"""Fail-closed transport verification and independent baseline artifact checks.

Only reads sealed allowed121 metadata and experiment evidence. Server STATUS is
hashed and preserved as an opaque artifact, never interpreted as development data.
Failed batches can be safely collected; transport validity never promotes them.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import zipfile

RUNTIME_SHA = "f2159d180ca24231506c68800ad117ed7f7b746f921edee91a29e4b88714413f"
INDEX_SHA = "68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81"
INPUT_SHA = "5e9a48240e84f5bbde8ed021812a5d05130afa9e4593b1bd46f96747dc4b7ac3"
RUNNER_SHA = "68b33ab612ae4dcf4804e2c2686479cde0acb140cc8744c78ad86215f1251e6d"
PROBE_SHA = "1091ccd2782968225e77272501135ed06946558fb65f3f7054c13982b421ae8f"
HEX = re.compile(r"^[0-9a-f]{64}$")
RESERVED = re.compile(r"^(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?$", re.I)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key: " + key)
        result[key] = value
    return result


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique_object,
                      parse_float=finite_float,
                      parse_constant=lambda value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise ValueError("Nonfinite JSON numeric overflow")
    return value


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def validate_prediction(row, expected):
    if not isinstance(row, dict) or not {"video_id", "frame_id", "x", "y"} <= set(row):
        raise ValueError("Prediction missing required fields")
    vid, fid = row["video_id"], row["frame_id"]
    if vid not in expected or type(fid) is not int or not 0 <= fid < expected[vid]["frame_count"]:
        raise ValueError("Prediction video/frame outside sealed scope")
    for key, dimension in (("x", "width"), ("y", "height")):
        if not finite_number(row[key]) or not 0 <= row[key] < expected[vid][dimension]:
            raise ValueError("Prediction coordinate invalid or outside frame")
    return vid


def validate_raw_detection(row):
    if not isinstance(row, dict) or not {"video_id", "input_frame_id", "width", "height", "detection"} <= set(row):
        raise ValueError("Raw detector row missing required fields")
    detection = row["detection"]
    if detection is None:
        return
    if not isinstance(detection, dict) or not {"x", "y", "conf"} <= set(detection):
        raise ValueError("Raw detector result must be None or x/y/conf object")
    for key, dimension in (("x", "width"), ("y", "height")):
        if not finite_number(detection[key]) or not 0 <= detection[key] < row[dimension]:
            raise ValueError("Raw detector coordinate invalid or outside frame")
    if not finite_number(detection["conf"]) or not 0.7 < detection["conf"] <= 1.0:
        raise ValueError("Raw detector confidence outside frozen sigmoid/threshold contract")


def load(path):
    return parse(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def safe_name(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\x00" in name:
        raise ValueError("Unsafe member path")
    path = PurePosixPath(name)
    parts = name.split("/")
    if path.is_absolute() or any(p in ("", ".", "..") or p.endswith((" ", ".")) or RESERVED.match(p) for p in parts):
        raise ValueError("Unsafe or ambiguous member path: " + name)
    return name


def manifest_rows(rows):
    if not isinstance(rows, list):
        raise ValueError("Expected file manifest list")
    result, insensitive = {}, set()
    for row in rows:
        name = safe_name(row["path"])
        if name in result or name.casefold() in insensitive:
            raise ValueError("Duplicate/case-colliding manifest member")
        if not HEX.fullmatch(row["sha256"]) or type(row["bytes"]) is not int or row["bytes"] < 0:
            raise ValueError("Invalid file hash/size")
        result[name] = {"path": name, "sha256": row["sha256"], "bytes": row["bytes"]}
        insensitive.add(name.casefold())
    return result


def verify_archive(archive, receipt, output):
    archive, receipt, output = map(Path, (archive, receipt, output))
    if output.exists():
        raise FileExistsError("Extraction target must be new")
    external = load(receipt)
    if not HEX.fullmatch(external.get("sha256", "")) or sha(archive) != external["sha256"]:
        raise ValueError("External archive SHA mismatch")
    declared = manifest_rows(external["files"])
    if external.get("members_verified") != len(declared) or external.get("crc_verified") is not True:
        raise ValueError("External receipt member/CRC declaration incomplete")
    if "EVIDENCE_MANIFEST.json" in declared:
        raise ValueError("Manifest self-reference forbidden")
    if sum(r["bytes"] for r in declared.values()) > 512 * 1024 * 1024:
        raise ValueError("Evidence exceeds bounded 512MiB scope")
    with zipfile.ZipFile(archive) as z:
        infos = z.infolist()
        names, insensitive = set(), set()
        for info in infos:
            name = safe_name(info.filename)
            if name in names or name.casefold() in insensitive:
                raise ValueError("Duplicate/case-colliding ZIP member")
            mode = info.external_attr >> 16
            kind = stat.S_IFMT(mode)
            if info.is_dir() or kind not in (0, stat.S_IFREG) or info.flag_bits & 1:
                raise ValueError("Symlink, special, directory, or encrypted ZIP member")
            names.add(name)
            insensitive.add(name.casefold())
        if names != set(declared) | {"EVIDENCE_MANIFEST.json"}:
            raise ValueError("ZIP and external member sets differ")
        if z.getinfo("EVIDENCE_MANIFEST.json").file_size > 2 * 1024 * 1024:
            raise ValueError("Unbounded embedded manifest")
        internal = manifest_rows(parse(z.read("EVIDENCE_MANIFEST.json"))["files"])
        if internal != declared:
            raise ValueError("Embedded/external member manifests differ")
        # Opening every payload to EOF validates its actual CRC independently.
        for name, row in declared.items():
            if z.getinfo(name).file_size != row["bytes"]:
                raise ValueError("Member size mismatch: " + name)
            h, count = hashlib.sha256(), 0
            with z.open(name) as src:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    h.update(block)
                    count += len(block)
            if count != row["bytes"] or h.hexdigest() != row["sha256"]:
                raise ValueError("Member SHA mismatch: " + name)
        # No writes occur until the complete member set, CRCs and SHAs pass.
        output.mkdir(parents=True, exist_ok=False)
        for info in infos:
            target = output.joinpath(*PurePosixPath(info.filename).parts)
            target.resolve().relative_to(output.resolve())
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, target.open("xb") as dst:
                for block in iter(lambda: src.read(1024 * 1024), b""):
                    dst.write(block)
        for name, row in declared.items():
            if sha(output / name) != row["sha256"]:
                raise ValueError("Extracted member differs: " + name)
    return dict(archive_sha256=external["sha256"], receipt_sha256=sha(receipt),
                payload_members=len(declared), zip_members=len(declared) + 1,
                payload_bytes=sum(r["bytes"] for r in declared.values()),
                all_member_crcs_and_sha256_verified=True, extracted_sha256_verified=True)


def jsonlines(path):
    with Path(path).open("r", encoding="utf-8") as f:
        for number, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError("Unexpected blank JSONL row")
            yield number, parse(line)


def verify_completed_batch(folder, index_path, runtime_manifest, final_assets=None):
    folder, index_path, runtime_manifest = map(Path, (folder, index_path, runtime_manifest))
    batch = load(folder / "batch_status.json")
    rc = int((folder / "exit_code.txt").read_text().strip())
    if batch.get("exit_code") != rc:
        raise ValueError("Batch exit receipts disagree")
    if batch.get("status") == "failed_preserved" and rc != 0 and batch.get("completed") is not True:
        return {"batch_status": "failed_preserved", "batch_accepted": False,
                "model_runs_reported": batch.get("model_runs"),
                "interpretation": "Failure evidence preserved; no successful batch/scientific acceptance inferred"}
    if not (batch.get("status") == "cpu_decode_gpu_model_acceptance_complete" and rc == 0
            and batch.get("completed") is True and batch.get("execute_requested") is True
            and batch.get("profile") == "native121" and batch.get("model_runs") == 2):
        raise ValueError("Not a completed native121 two-arm execution")
    if sha(index_path) != INDEX_SHA or sha(runtime_manifest) != RUNTIME_SHA:
        raise ValueError("Local sealed input/runtime metadata identity changed")
    index = load(index_path)["clips"]
    expected = {v["clip_id"]: v for v in index}
    if len(expected) != 121 or len(index) != 121 or sum(v["frame_count"] for v in index) != 19778:
        raise ValueError("Wrong native121 profile")
    assets = batch["asset_verification"]
    for key, value in (("runtime_manifest_sha256", RUNTIME_SHA), ("runtime_files", 54),
                       ("native_index_sha256", INDEX_SHA), ("input_manifest_sha256", INPUT_SHA),
                       ("videos", 121), ("frames_each_arm", 19778), ("all_input_video_sha256_verified", True)):
        if assets.get(key) != value:
            raise ValueError("Batch identity disagreement: " + key)
    if batch.get("runner_sha256") != RUNNER_SHA or batch.get("probe_sha256") != PROBE_SHA:
        raise ValueError("Frozen runner/probe source changed")
    if batch.get("training_runs") != 0 or batch.get("labels_read") is not False:
        raise ValueError("Batch scope mismatch")
    media = load(folder / "native_media_preflight.json").get("rows", [])
    if len(media) != 121 or {v["video_id"] for v in media} != set(expected):
        raise ValueError("Native media preflight coverage incomplete")
    for row in media:
        clip = expected[row["video_id"]]
        if row.get("native_pts_match") is not True or any(row.get(k) != clip[v] for k, v in (("frames", "frame_count"), ("width", "width"), ("height", "height"))):
            raise ValueError("Native media preflight failed")
        if any(type(row.get(k)) not in (int, float) or abs(row[k] - t) > 1e-9
               for k, t in (("first_pts", clip["pts_seconds"][0]), ("last_pts", clip["pts_seconds"][-1]))):
            raise ValueError("Native media preflight time bounds differ")
    arms = {a["name"]: a for a in batch["arms"]}
    if len(batch["arms"]) != 2 or set(arms) != {"S0", "S1"}:
        raise ValueError("Unexpected arms")
    checks = []
    for name in ("S0", "S1"):
        arm, base = arms[name], folder / name
        if arm.get("exit_code") != 0 or (base / "exit_code.txt").read_text().strip() != "0":
            raise ValueError("Arm exit failure")
        status, probe = load(base / "run_status.json"), load(base / "probe_summary.json")
        videos = status.get("videos", [])
        if (status.get("status") != "ok" or status.get("validation", {}).get("n_errors") != 0
                or len(videos) != 121 or {v["video_id"] for v in videos} != set(expected)):
            raise ValueError("Official run status incomplete")
        counts = {}
        for row in videos:
            if row.get("status") != "ok" or row.get("frames") != expected[row["video_id"]]["frame_count"] or row.get("cpu_fallback"):
                raise ValueError("Run has incomplete frames/fallback")
            counts[row["video_id"]] = row["predictions"]
        pred_path, raw_path = base / "predictions.jsonl", base / "probe_raw_ball.jsonl"
        if not raw_path.is_file():
            raise ValueError("Raw detector file missing: cannot locally recompute stream from summary")
        pred_sha, raw_sha = sha(pred_path), sha(raw_path)
        if pred_sha != arm["predictions_sha256"] or raw_sha != probe["raw_ball_sha256"] or probe != arm["probe"]:
            raise ValueError("Arm source SHA or embedded probe receipt mismatch")
        if probe.get("launcher_sha256") != PROBE_SHA or probe.get("official_run_exit") != 0:
            raise ValueError("Probe source/exit mismatch")
        pred_counts = Counter()
        for _, row in jsonlines(pred_path):
            vid = validate_prediction(row, expected)
            pred_counts[vid] += 1
        if {v: pred_counts[v] for v in expected} != counts:
            raise ValueError("Prediction JSONL count disagrees with runner")
        desired = [(None, 0, 512, 288)]
        for c in index:
            desired.extend((c["clip_id"], i, c["width"], c["height"]) for i in range(c["frame_count"]))
        observed = Counter()
        total = 0
        for number, row in jsonlines(raw_path):
            if number > len(desired):
                raise ValueError("Extra detector call")
            validate_raw_detection(row)
            observed_tuple = (row.get("video_id"), row.get("input_frame_id"), row.get("width"), row.get("height"))
            if observed_tuple != desired[number - 1] or any(type(row.get(k)) is not int for k in ("input_frame_id", "width", "height")):
                raise ValueError("Raw detector call order/identity mismatch")
            observed[row["video_id"] or "__prepare_warmup__"] += 1
            total += 1
        expected_calls = {"__prepare_warmup__": 1, **{v: c["frame_count"] for v, c in expected.items()}}
        if total != 19779 or dict(observed) != expected_calls or probe["calls"] != expected_calls:
            raise ValueError("Raw detector coverage incomplete")
        backend = status.get("solution_info", {}).get("backend")
        if backend not in ("tensorrt_built", "tensorrt_cached"):
            raise ValueError("Non-TensorRT model path")
        if name == "S1":
            if backend != "tensorrt_cached" or status["timing"]["engine_build_sec"] != 0:
                raise ValueError("S1 did not reuse unchanged cached engine")
            for vid, c in expected.items():
                r = probe["native_time_receipts"].get(vid, {})
                if (r.get("native_pts_count") != c["frame_count"] or r.get("video_pts_index_count") != c["frame_count"]
                        or r.get("sources") != ["actual_video_pts_pyav"] or r.get("fps_estimation_used") is not False):
                    raise ValueError("P1 actual native PTS receipt missing")
        checks.append(dict(arm=name, videos=121, frames=19778, raw_calls_including_warmup=total,
                           predictions=sum(pred_counts.values()), predictions_sha256=pred_sha,
                           locally_recomputed_raw_ball_sha256=raw_sha, backend=backend))
    if checks[0]["locally_recomputed_raw_ball_sha256"] != checks[1]["locally_recomputed_raw_ball_sha256"] or batch.get("raw_ball_stream_identical") is not True:
        raise ValueError("S0/P1 detector streams differ")
    engine = batch.get("frozen_shared_engine", [])
    if len(engine) != 1 or not HEX.fullmatch(engine[0].get("sha256", "")):
        raise ValueError("Frozen engine identity missing")
    if final_assets is None:
        raise ValueError("Separate post-batch 54-runtime/engine identity receipt is required")
    end = load(final_assets)
    if end.get("checked_after_batch") is not True or end.get("batch_status_sha256") != sha(folder / "batch_status.json"):
        raise ValueError("Final asset check is not bound to this completed batch")
    if end.get("runtime_manifest_sha256") != RUNTIME_SHA or end.get("runtime_files") != 54:
        raise ValueError("Final runtime identity differs")
    local_runtime = manifest_rows(load(runtime_manifest)["files"])
    if manifest_rows(end["files"]) != local_runtime:
        raise ValueError("Post-batch runtime files differ from sealed54")
    end_engines = end.get("engines", [])
    if len(end_engines) != 2 or {e["arm"] for e in end_engines} != {"S0", "S1"}:
        raise ValueError("Both post-batch engines must be identified")
    for e in end_engines:
        if any(e.get(k) != engine[0][k] for k in ("path", "bytes", "sha256")):
            raise ValueError("Post-batch engine differs")
    return dict(batch_status=batch["status"], batch_accepted=True, arms=checks,
                raw_ball_stream_identical_locally_recomputed=True,
                frozen_engine_sha256=engine[0]["sha256"], final_runtime_files_matched=54,
                final_assets_receipt_sha256=sha(final_assets),
                limits=["Runtime/engine post-run SHA values are server attestations matched to frozen local identities; engine payloads are not included.",
                        "Official CPU decode plus GPU models only; GPU decoder acceptance and clean speed benchmark are not established.",
                        "No scoring, protected-label reading, independent-generalization or full-video-F1 claim."])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--archive", required=True)
    p.add_argument("--receipt", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--report", required=True)
    p.add_argument("--native-index", required=True)
    p.add_argument("--runtime-manifest", required=True)
    p.add_argument("--final-assets")
    a = p.parse_args()
    report = dict(created_utc=datetime.now(timezone.utc).isoformat(), verifier_sha256=sha(__file__),
                  archive_verified=False, batch_accepted=False)
    if Path(a.report).exists():
        raise FileExistsError("Verification report must be new")
    try:
        report["transport"] = verify_archive(a.archive, a.receipt, a.output)
        report["archive_verified"] = True
        report["batch"] = verify_completed_batch(a.output, a.native_index, a.runtime_manifest, a.final_assets)
        report["batch_accepted"] = report["batch"]["batch_accepted"]
        report["status"] = "verified_completed_batch" if report["batch_accepted"] else "verified_failure_evidence"
        rc = 0
    except Exception as exc:
        report.update(status="verification_failed", error_type=type(exc).__name__, error=str(exc))
        rc = 1
    save(a.report, report)
    print(json.dumps(report, ensure_ascii=False))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
