"""Assemble an isolated P1 PTS candidate without changing any parent asset."""
from pathlib import Path
import hashlib
import json
import shutil

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT.parent / "20261102_research_foundation/versions/v001"
TARGET = ROOT / "versions/pts_v001"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    manifest = json.loads((PARENT / "runtime_manifest.json").read_text("utf-8"))
    assert len(manifest["files"]) == 54
    root = TARGET / "participant"
    root.mkdir(parents=True, exist_ok=True)
    inherited = []
    for item in manifest["files"]:
        source, dest = PARENT / "participant" / item["path"], root / item["path"]
        assert sha(source) == item["sha256"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            assert sha(dest) == item["sha256"], "Refusing to replace modified runtime"
        else:
            shutil.copyfile(source, dest)
        assert sha(dest) == item["sha256"]
        inherited.append(item["path"])
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        rows.append({"path": rel, "bytes": path.stat().st_size, "sha256": sha(path),
                     "source": "unchanged_stage1" if rel in inherited else "pts_v001_added"})
    added = {x["path"] for x in rows if x["source"] == "pts_v001_added"}
    assert added == {"pingpang/participant/native_time_parallel.py", "pingpang/participant/p1_pts_parallel.py", "basketball/participant/p1_pts_parallel.py"}
    result = {"schema_version": 1, "root": "participant", "parent_manifest_sha256": sha(PARENT / "runtime_manifest.json"),
              "parent_files_unchanged": 54, "files": rows,
              "entry": "participant.p1_pts_parallel:Solution", "status": "local_candidate_not_adopted"}
    (TARGET / "runtime_manifest.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"files": len(rows), "parent_files_unchanged": 54, "manifest_sha256": sha(TARGET / "runtime_manifest.json")}))


if __name__ == "__main__":
    main()
