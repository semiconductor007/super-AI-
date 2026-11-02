"""Create a local, SHA/CRC verified server payload; never uploads or executes it."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zipfile
from baseline_server_batch import assets, sha


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", required=True, type=Path)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--native-index", required=True, type=Path)
    ap.add_argument("--profile", choices=("native15", "native121"), required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--receipt", required=True, type=Path)
    a = ap.parse_args()
    r = a.experiment.resolve()
    runtime, index, manifest = assets(SimpleNamespace(version=r / "versions/v001", input=a.input.resolve(), native_index=a.native_index.resolve(), development_ids=r / "data/development_videos.json", protected_ids=r / "data/protected_videos.json", profile=a.profile))
    files = {}
    for row in manifest["files"]:
        files["research_foundation/versions/v001/participant/" + row["path"]] = runtime / row["path"]
    for path in (r / "versions/v001/runtime_manifest.json", r / "versions/v001/BASELINE.json", r / "analysis/baseline_build_receipt.json"):
        files["research_foundation/" + path.relative_to(r).as_posix()] = path
    for path in sorted((r / "code").glob("baseline*.py")):
        files["research_foundation/code/" + path.name] = path
    for name in ("data_policy.json", "development_videos.json", "protected_videos.json"):
        files["research_foundation/data/" + name] = r / "data" / name
    files["research_foundation/code/baseline_runbook.txt"] = r / "code/baseline_runbook.txt"
    files["research_foundation/policy/AGENTS.snapshot.md"] = a.workspace / "AGENTS.md"
    prefix = "research_foundation/input/" + a.profile + "/"
    files[prefix + "manifest.json"] = a.input / "manifest.json"
    files[prefix + "native_index.json"] = a.native_index
    for clip in index["clips"]:
        files[prefix + clip["path"]] = a.input / clip["path"]
    if a.output.exists() or a.receipt.exists():
        raise FileExistsError("Refusing to replace existing payload / receipt")
    a.output.parent.mkdir(parents=True, exist_ok=True)
    records = [{"path": rel, "bytes": path.stat().st_size, "sha256": sha(path)} for rel, path in sorted(files.items())]
    payload_manifest = {"profile": a.profile, "runtime_frames": sum(c["frame_count"] for c in index["clips"]), "videos": len(index["clips"]), "contains_protected_video_content": False, "contains_labels": False, "server_execution_performed": False, "files": records}
    with zipfile.ZipFile(a.output, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for rel, path in sorted(files.items()):
            z.write(path, rel)
        z.writestr("PAYLOAD_MANIFEST.json", json.dumps(payload_manifest, ensure_ascii=False, indent=2) + "\n")
    with zipfile.ZipFile(a.output) as z:
        if z.testzip() is not None:
            raise ValueError("Payload CRC check failed")
        for row in records:
            data = z.read(row["path"])
            if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"Payload member mismatch: {row['path']}")
    receipt = {"archive": str(a.output.resolve()), "sha256": sha(a.output), "archive_bytes": a.output.stat().st_size, "uncompressed_bytes": sum(x["bytes"] for x in records), "crc_verified": True, "member_sha256_verified": True, **payload_manifest}
    a.receipt.parent.mkdir(parents=True, exist_ok=True)
    a.receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "files"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
