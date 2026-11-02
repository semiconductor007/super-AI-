"""Prepare a small runtime-only payload; verify existing native121 locally.

No server connection. The future batch requires the previous native121 media
and fixed engine already on the same development server, checked again there.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile
import hashlib


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--payload-revision", choices=("v001", "v002"), default="v001")
    a = ap.parse_args()
    w = a.workspace.resolve()
    exp = Path(__file__).resolve().parents[1]
    foundation = w / "experiments/20261102_research_foundation"
    a.output = a.output.resolve()
    a.output.mkdir(parents=True, exist_ok=False)
    # Reuse these exact frozen auxiliary helpers; they are not runtime imports.
    for name in ("baseline_server_batch.py", "baseline_inference_probe.py"):
        src, dst = foundation / "code" / name, exp / "code" / name
        if dst.exists():
            if sha(dst) != sha(src):
                raise ValueError("Frozen support script mismatch")
        else:
            shutil.copyfile(src, dst)
    data = exp / "data"
    data.mkdir(exist_ok=True)
    sources = {name: foundation / "data" / name for name in ("development_videos.json", "protected_videos.json")}
    sources["parent_runtime_manifest.json"] = foundation / "versions/v001/runtime_manifest.json"
    for name, source in sources.items():
        target = data / name
        if target.exists():
            if sha(source) != sha(target):
                raise ValueError("Policy/parent source mismatch")
        else:
            shutil.copyfile(source, target)
    version = exp / "versions/pts_v001"
    native = foundation / "cache/native121"
    protocol = {
        "schema": 1, "purpose": "engineering equivalence and diagnostic ABBA speed; no new algorithm",
        "order": ["A1", "B1", "B2", "A2"], "videos_per_arm": 121, "frames_per_arm": 19778,
        "runtime_manifest_sha256": sha(version / "runtime_manifest.json"),
        "parent_manifest_sha256": sha(data / "parent_runtime_manifest.json"),
        "input_manifest_sha256": sha(native / "manifest.json"),
        "native_index_sha256": sha(native / "native_index.json"),
        "development_ids_sha256": sha(data / "development_videos.json"),
        "protected_ids_sha256": sha(data / "protected_videos.json"),
        "support_sha256": {name: sha(exp / "code" / name) for name in ("baseline_server_batch.py", "baseline_inference_probe.py", "pts_engine_preflight.py", "pts_inference_probe.py")},
        "engine_sha256": "ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a",
        "new_algorithm_thresholds": False, "labels_loaded": False, "cold_build_allowed": False,
        "adoption_gates": ["all 4 arms complete with no CPU model fallback",
                           "all raw ball streams and final predictions byte-identical",
                           "121 native-PTS receipts complete in each arm; B uses AUTO2 without fallback",
                           "same existing engine SHA, no rebuild, unchanged 54 parent runtime assets",
                           "report every timing and ABBA means; measured gain is diagnostic only"],
        "speed_claim_exclusions": ["official GPU-decode FPS", "training", "full precision/F1", "hidden-test generalization"]}
    protocol_path = data / ("pts_server_protocol_" + a.payload_revision + ".json")
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Refusing to overwrite a sealed protocol")
    else:
        save(protocol_path, protocol)
    command = [sys.executable, "-B", str(exp / "code/pts_server_batch.py"),
               "--version", str(version), "--parent-manifest", str(data / "parent_runtime_manifest.json"),
               "--protocol", str(protocol_path), "--input", str(native), "--native-index", str(native / "native_index.json"),
               "--development-ids", str(data / "development_videos.json"), "--protected-ids", str(data / "protected_videos.json"),
               "--server-root", str(w), "--engine-cache", str(a.output / "server_only_existing_engine"),
               "--output", str(a.output / "plan")]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    save(a.output / "plan_command.json", {"command": command, "exit_code": result.returncode, "stdout": result.stdout, "stderr": result.stderr})
    if result.returncode:
        raise RuntimeError("Local plan-only check failed; artifacts preserved")
    files = {}
    for path in version.rglob("*"):
        if path.is_file():
            files["stage2/versions/pts_v001/" + path.relative_to(version).as_posix()] = path
    for name in ("pts_server_batch.py", "pts_engine_preflight.py", "pts_inference_probe.py", "baseline_server_batch.py", "baseline_inference_probe.py"):
        files["stage2/code/" + name] = exp / "code" / name
    for name in (*sources, protocol_path.name):
        files["stage2/data/" + name] = data / name
    files["stage2/policy/AGENTS.snapshot.md"] = w / "AGENTS.md"
    rows = [{"path": rel, "sha256": sha(path), "bytes": path.stat().st_size} for rel, path in sorted(files.items())]
    archive_path = exp / ("versions/pts_server_payload_" + a.payload_revision + ".zip")
    with zipfile.ZipFile(archive_path, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for rel, path in sorted(files.items()):
            archive.write(path, rel)
        archive.writestr("PAYLOAD_MANIFEST.json", json.dumps({"files": rows, "contains_labels": False,
                           "contains_video_content": False, "requires_existing_native121_and_engine": True}, ensure_ascii=False, indent=2))
    with zipfile.ZipFile(archive_path) as archive:
        if archive.testzip() or len(archive.namelist()) != len(rows) + 1:
            raise ValueError("Payload CRC/inventory failed")
        for row in rows:
            content = archive.read(row["path"])
            if len(content) != row["bytes"] or hashlib.sha256(content).hexdigest() != row["sha256"]:
                raise ValueError("Payload hash mismatch")
    receipt = {"prepared_only": True, "server_connections": 0, "model_runs": 0,
               "payload_sha256": sha(archive_path), "payload_bytes": archive_path.stat().st_size,
               "payload_members": len(rows) + 1, "protocol_sha256": sha(protocol_path),
               "native121_local_assets_verified": True, "files": rows}
    save(a.output / "run_status.json", {"completed": True, "exit_code": 0, **receipt})
    save(exp / ("analysis/pts_server_readiness_" + a.payload_revision + ".json"), receipt)
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
