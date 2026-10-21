"""Restore an exact independent runtime from the verified input ZIP + overlay.

Only Python's standard library is needed. No execution, training or downloads.
Existing output directories are rejected; source files are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ZIP_SHA = "8d1cd86dd72a4e233d9908b712f3b0557d917af387e40a4e39ac1e3dc8a655bd"
PREFIX = "project/experiments/20261018_p3_compact_diagnostics/versions/v001/participant/"
ADDITIONAL = {
    "pingpang/participant/weights/existence_gate_v001.npz":
        "project/deepseek_audit/20261020_pingpang_idea_review/candidate/model/existence_gate_v001.npz",
    "pingpang/participant/weights/contact_fallback_v001.npz":
        "project/deepseek_audit/experiments/20261020_3d_fallback_gate/candidate/participant/pingpang/participant/weights/contact_fallback_v001.npz",
}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()

def restore(archive, output, manifest, prefix, overlay=None):
    if output.exists():
        raise FileExistsError(f"Use a new independent directory: {output}")
    rows = json.loads(manifest.read_text())["files"]
    payload = []
    for row in rows:
        rel = PurePosixPath(row["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError("Unsafe manifest path")
        local = overlay / str(rel) if overlay else None
        if local is not None and local.is_file():
            data = local.read_bytes()
        else:
            member = ADDITIONAL.get(str(rel), prefix+str(rel)) if overlay else prefix+str(rel)
            data = archive.read(member)
        if len(data) != row["bytes"] or hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError("Asset mismatch: "+str(rel))
        payload.append((rel, data))
    # Validate every member before creating the destination.
    for rel, data in payload:
        p = output / str(rel)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
    return len(payload)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--public-output", type=Path)
    args = ap.parse_args()
    if sha(args.archive) != ZIP_SHA:
        raise ValueError("Wrong or modified v002 input archive")
    with zipfile.ZipFile(args.archive) as z:
        n = restore(z, args.output, ROOT/"runtime_manifest.json", PREFIX, ROOT/"overlay")
        public = None
        if args.public_output:
            public = restore(z, args.public_output, ROOT/"public_input_manifest.json",
                             "project/participant/pingpang/public_data/")
    print(json.dumps(dict(runtime_files=n, public_files=public,
                          archive_sha256=ZIP_SHA, output=str(args.output.resolve())),ensure_ascii=False))

if __name__ == "__main__":
    main()
