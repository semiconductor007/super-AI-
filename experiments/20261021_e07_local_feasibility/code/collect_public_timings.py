"""Collect ONE existing successful public-15 run; no SSH, GPU or inference.

Uses only the Python standard library. Creates a new archive after all inputs
pass validation. Reads exactly the public run status and its 30 diagnostics.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

PUBLIC_IDS = {"v000001", "v000010", "v000019", "v000028", "v000037",
              "v000038", "v000047", "v000057", "v000066", "v000075",
              "v000085", "v000094", "v000095", "v000106", "v000117"}


def collect(run_root, archive):
    run_root, archive = run_root.resolve(strict=True), archive.absolute()
    if archive.exists():
        raise FileExistsError("Never overwrite an existing evidence archive")
    if not archive.parent.is_dir():
        raise FileNotFoundError("Create/select an existing output parent first")
    status_path = run_root / "run_status.json"
    status_bytes = status_path.read_bytes()
    status = json.loads(status_bytes.decode("utf-8-sig"))
    videos = status["videos"]
    assert status["status"] == "ok", "Run is not successful"
    assert len(videos) == 15 and {v["video_id"] for v in videos} == PUBLIC_IDS, "Not the fixed public 15"
    assert all(v["status"] == "ok" for v in videos), "Some videos failed"
    assert sum(v["frames"] for v in videos) == 2109, "Unexpected public frame count"
    sources = [("run_status.json", status_path)]
    for video in sorted(PUBLIC_IDS):
        for suffix in ("_performance.json", "_events.json"):
            relative = "diagnostics/" + video + suffix
            path = run_root / relative
            # Do not follow a diagnostic symlink to an unrelated data tree.
            assert not path.is_symlink(), "Diagnostic symlinks are not accepted"
            path.resolve(strict=True).relative_to(run_root)
            assert path.stat().st_size <= 16 * 1024 * 1024, "Unexpected diagnostic size"
            sources.append((relative, path))
    manifest = {"scope": "existing public-15 diagnostics only; no model/video/GT reads",
                "source_run": str(run_root), "frames": 2109, "videos": sorted(PUBLIC_IDS),
                "files": []}
    # Capture immutable payloads before creating any output; reread status to
    # reject a run being overwritten between identity validation and collection.
    payloads = [(relative, path.read_bytes()) for relative, path in sources]
    assert status_path.read_bytes() == status_bytes, "Run status changed during collection"
    for name, data in payloads:
        json.loads(data.decode("utf-8-sig"))
        manifest["files"].append({"path": name, "bytes": len(data),
                                  "sha256": hashlib.sha256(data).hexdigest()})
    payloads.append(("collection_manifest.json", (json.dumps(manifest, ensure_ascii=False, indent=2)+"\n").encode("utf-8")))
    # Exclusive creation protects prior evidence. No extraction or source writes.
    with archive.open("xb") as handle:
        with tarfile.open(fileobj=handle, mode="w:gz") as target:
            for name, data in payloads:
                member = tarfile.TarInfo(name)
                member.size, member.mode, member.mtime = len(data), 0o644, 0
                target.addfile(member, io.BytesIO(data))
    return {"status": "collected", "archive": str(archive), "members": len(payloads),
            "bytes": archive.stat().st_size, "sha256": hashlib.sha256(archive.read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--archive", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(collect(args.run_root, args.archive), ensure_ascii=False))


if __name__ == "__main__":
    main()
