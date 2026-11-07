"""Copy the frozen seven runtimes and original33 media into one label-free job."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
CANDIDATES = EXP / "candidates_v001.json"
CANDIDATES_SHA = "1aef0f824610fb5136da4ffdd7a600c1dce6cddf8e19df273722860f987cae14"
spec = importlib.util.spec_from_file_location("fixed33_packet_transport", EXP / "code/fixed33_transport.py")
transport = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transport)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def safe(name):
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or str(path) != name or ":" in name or "\\" in name:
        raise ValueError("Invalid relative packet member: " + name)
    return name


def exact(path, digest, size=None):
    if not path.is_file() or (size is not None and path.stat().st_size != size) or sha(path) != digest:
        raise ValueError("Frozen asset differs: " + str(path))


def identity_sources(value):
    """Only use local alternatives already named by the frozen identity evidence."""
    output = {}
    if isinstance(value, dict):
        if "local_identity_source" in value and "sha256" in value:
            output.setdefault(value["sha256"], []).append(ROOT / value["local_identity_source"])
        for child in value.values():
            for digest, paths in identity_sources(child).items():
                output.setdefault(digest, []).extend(paths)
    elif isinstance(value, list):
        for child in value:
            for digest, paths in identity_sources(child).items():
                output.setdefault(digest, []).extend(paths)
    return output


def launcher_script():
    fixed = transport.FIXED
    return f'''#!/usr/bin/env bash
set -u
source /mnt/storage/competition_setup/env.sh
cd {shlex.quote(fixed["server_base"])}
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
start=$(date +%s%N)
timeout --signal=TERM --kill-after=30s {fixed["timeout_seconds"]}s {shlex.join(fixed["execute_command"])}
rc=$?
finish=$(date +%s%N)
printf '%s\\n' "$rc" > runs/launcher_exit_code.txt
python -B - "$start" "$finish" "$rc" <<'TIMING_PY'
from pathlib import Path
import json,sys
Path('runs/launcher_timing.json').write_text(json.dumps(dict(process_wall_seconds=(int(sys.argv[2])-int(sys.argv[1]))/1e9,exit_code=int(sys.argv[3]),scope='outer whole process including imports, preflight, decoding, inference and cleanup'))+'\\n')
TIMING_PY
exit "$rc"
'''


def prepare(args):
    exact(CANDIDATES, CANDIDATES_SHA)
    frozen = read(CANDIDATES)
    if len(frozen["arms"]) != 7 or frozen["protocol"]["decoder"] != "cpu":
        raise ValueError("Fixed seven-arm CPU/native protocol differs")
    data_path = args.data / "data_manifest.json"
    data = read(data_path)
    if data["schema"] != "confirmation33_data.v1" or data["input_directory"] != "input/native33":
        raise ValueError("Unexpected prepared33 data schema")
    allowed = set(read(ROOT / frozen["scope_source"])["video_ids"])
    exact(ROOT / frozen["scope_source"], frozen["scope_source_sha256"])
    if len(allowed) != 33 or set(data["video_ids"]) != allowed or len(data["clips"]) != 33:
        raise ValueError("Input scope differs from frozen confirmation33")
    alternatives, evidence_sha = {}, {}
    for name, digest in frozen["identity_evidence_sha256"].items():
        path = EXP / "analysis" / name
        exact(path, digest)
        evidence_sha[path.relative_to(ROOT).as_posix()] = digest
        for key, paths in identity_sources(read(path)).items():
            alternatives.setdefault(key, []).extend(paths)
    files, origins, repairs = {}, {}, []
    for arm in frozen["arms"]:
        exact(ROOT / arm["source_manifest"], arm["source_manifest_sha256"])
        for row in arm["files"]:
            name = safe("versions/" + arm["name"] + "/participant/" + safe(row["path"]))
            source = ROOT / arm["source_runtime"] / row["path"]
            if not source.is_file():
                source = next((p for p in alternatives.get(row["sha256"], []) if p.is_file()), None)
                if source is None:
                    raise FileNotFoundError("No frozen local asset source: " + name)
                repairs.append(dict(member=name, local_source=source.relative_to(ROOT).as_posix(), sha256=row["sha256"]))
            exact(source, row["sha256"], row["bytes"])
            files[name], origins[name] = source, row["sha256"]
    native = args.data / data["input_directory"]
    manifest_path = native / "manifest.json"
    exact(manifest_path, data["manifest_sha256"])
    files["input/native33/manifest.json"] = manifest_path
    for clip in data["clips"]:
        name = "input/native33/" + safe(clip["path"])
        source = native / clip["path"]
        exact(source, clip["media_sha256"], clip.get("bytes"))
        files[name] = source
    for name, source in {
        "candidates_v001.json": CANDIDATES,
        "data_manifest.json": data_path,
        "code/run_fixed33_batch.py": EXP / "code/run_fixed33_batch.py",
        "code/public_heads_batch.py": EXP / "code/public_heads_batch.py",
        "rules/AGENTS.md": ROOT / "AGENTS.md",
    }.items():
        if not source.is_file():
            raise FileNotFoundError(source)
        files[name] = source
    bundle = args.output / "bundle"
    for name, source in files.items():
        target = bundle / safe(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        if name in origins:
            exact(target, origins[name])
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    payload = dict(schema="confirmation33_packet.v1", files=rows, labels_included=False,
        candidates_sha256=CANDIDATES_SHA, data_manifest_sha256=sha(data_path),
        videos=33, frames=sum(c["frame_count"] for c in data["clips"]), runtime_arms=7,
        external_assets=[], external_engine=frozen["engine"], local_same_sha_asset_copies=repairs,
        source_identity_evidence_sha256=evidence_sha, training_runs=0, score_runs=0)
    save(bundle / "PAYLOAD_MANIFEST.json", payload)
    archive = args.output / "fixed33_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as stream:
        for row in rows:
            stream.write(bundle / row["path"], row["path"])
        stream.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as stream:
        expected = {row["path"] for row in rows} | {"PAYLOAD_MANIFEST.json"}
        if stream.testzip() is not None or len(stream.namelist()) != len(expected) or set(stream.namelist()) != expected:
            raise ValueError("Archive CRC/membership differs")
        for row in rows:
            if hashlib.sha256(stream.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("Archive member hash differs: " + row["path"])
    plan_command = [sys.executable, "-B", str(bundle / "code/run_fixed33_batch.py"),
                    "--bundle-root", str(bundle), "--output", str(args.output / "plan_check")]
    checked = subprocess.run(plan_command, capture_output=True, text=True)
    (args.output / "plan_check.log").write_text(checked.stdout + checked.stderr, encoding="utf-8")
    if checked.returncode:
        raise RuntimeError("Local fixed33 plan-only validation failed")
    plan_receipt = read(args.output / "plan_check/batch_receipt.json")
    if not plan_receipt["plan_validated"] or plan_receipt["model_runs_started"] != 0:
        raise ValueError("Plan-only check did not validate or started models")
    fixed = transport.FIXED
    job = dict(**fixed, archive_local_path=archive.relative_to(ROOT).as_posix(),
               archive_bytes=archive.stat().st_size, archive_sha256=sha(archive))
    save(args.output / "job.json", job)
    (args.output / "launch_preview.sh").write_text(launcher_script(), encoding="utf-8", newline="\n")
    check_command = [sys.executable, "-B", str(EXP / "code/fixed33_transport.py"),
                     "--packet", str(args.output), "--check"]
    checked_transport = subprocess.run(check_command, capture_output=True, text=True)
    (args.output / "transport_check.log").write_text(checked_transport.stdout + checked_transport.stderr, encoding="utf-8")
    if checked_transport.returncode:
        raise RuntimeError("Local sealed-transport check failed")
    receipt = dict(completed=True, candidates_sha256=CANDIDATES_SHA,
        archive=str(archive.resolve()), archive_bytes=archive.stat().st_size, archive_sha256=job["archive_sha256"],
        payload_manifest_sha256=sha(bundle / "PAYLOAD_MANIFEST.json"), data_manifest_sha256=sha(data_path),
        prepared_data_directory=str(args.data.resolve()), files=len(rows), runtime_arms=7,
        videos=33, frames=payload["frames"], local_same_sha_asset_copies=repairs,
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in
            (Path(__file__), EXP / "code/fixed33_transport.py", EXP / "code/run_fixed33_batch.py", EXP / "code/public_heads_batch.py")},
        plan_check_command=plan_command, transport_check_command=check_command,
        plan_check_exit_code=checked.returncode, transport_check_exit_code=checked_transport.returncode,
        execute_command=fixed["execute_command"], server_base=fixed["server_base"],
        decoder="cpu", preserve_original_native_media=True, network_calls=0, inference_runs=0,
        training_runs=0, score_runs=0, labels_included=False,
        boundary="Only local packaging and plan checks; GPU execution and runtime availability are not yet verified")
    save(args.output / "receipt.json", receipt)
    save(EXP / "analysis/packet_preparation_v001.json", receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k not in ("source_sha256", "local_same_sha_asset_copies")}, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=EXP / "runs/data_v001")
    parser.add_argument("--output", type=Path, default=EXP / "runs/packet_v001")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(),
        command=getattr(sys, "orig_argv", [sys.executable, *sys.argv]), completed=False, exit_code=1,
        network_calls=0, inference_runs=0, training_runs=0, score_runs=0)
    save(args.output / "run_status.json", state)
    try:
        prepare(args)
        state.update(completed=True, exit_code=0)
    except BaseException:
        state["error"] = traceback.format_exc()
        (args.output / "stderr.log").write_text(state["error"], encoding="utf-8")
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - started)
        save(args.output / "run_status.json", state)
        (args.output / "exit_code.txt").write_text(str(state["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
