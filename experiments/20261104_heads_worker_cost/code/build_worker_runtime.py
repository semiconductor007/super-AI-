"""Copy the sealed 73-file runtime byte-for-byte, then install new modules only."""
import hashlib
import json
from pathlib import Path
import shutil
import argparse

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
OLD = WORK / "experiments/20261103_heads_runtime_and_3d/versions/heads_runtime_v001"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh-new", action="store_true")
    args = ap.parse_args()
    manifest_path = OLD / "runtime_manifest.json"
    assert sha(manifest_path) == "e41bcbb4162099459dbb63ccef83ddec7ee38c361acde361f683dfb8d58eb8e7"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    dest = EXP / "versions/heads_worker_v001/participant"
    dest.mkdir(parents=True, exist_ok=args.refresh_new)
    for row in manifest["files"]:
        source = OLD / "participant" / row["path"]
        assert sha(source) == row["sha256"]
        target = dest / row["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if not args.refresh_new:
            shutil.copyfile(source, target)
        assert sha(target) == row["sha256"]
    for source in sorted((EXP / "code/runtime_new").rglob("*.py")):
        target = dest / "pingpang/participant" / source.relative_to(EXP / "code/runtime_new")
        assert args.refresh_new or not target.exists()
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    doc = dict(schema="heads_worker_runtime_assets.v1", original_runtime_sha256=sha(manifest_path),
               previous_files_unchanged=len(manifest["files"]), original_parent_files_unchanged=57,
               files=[dict(path=p.relative_to(dest).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
                      for p in sorted(dest.rglob("*")) if p.is_file()])
    (dest.parent / "runtime_manifest.json").write_text(json.dumps(doc, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(dict(files=len(doc["files"]), unchanged=len(manifest["files"]), manifest_sha256=sha(dest.parent/"runtime_manifest.json"))))


if __name__ == "__main__":
    main()
