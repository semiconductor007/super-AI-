"""Read-only media/runtime provenance gate; run before a future PTS comparison."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT.parent / "20261102_research_foundation"
VERSION = ROOT / "versions/pts_v001"
def load(p): return json.loads(p.read_text("utf-8"))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

started = datetime.now(timezone.utc).isoformat()
parent_manifest = BASE / "versions/v001/runtime_manifest.json"
assert sha(parent_manifest) == "f2159d180ca24231506c68800ad117ed7f7b746f921edee91a29e4b88714413f"
parent = load(parent_manifest)
current = load(VERSION / "runtime_manifest.json")
assert current["parent_manifest_sha256"] == sha(parent_manifest)
listed = {row["path"]: row for row in current["files"]}
actual = {p.relative_to(VERSION / "participant").as_posix() for p in (VERSION / "participant").rglob("*") if p.is_file()}
assert actual == set(listed) and len(actual) == 57
for row in parent["files"]:
    assert listed[row["path"]]["source"] == "unchanged_stage1"
    assert listed[row["path"]]["sha256"] == row["sha256"]
    assert listed[row["path"]]["bytes"] == row["bytes"]
    assert sha(BASE / "versions/v001/participant" / row["path"]) == row["sha256"]
for row in current["files"]:
    path = VERSION / "participant" / row["path"]
    assert sha(path) == row["sha256"] and path.stat().st_size == row["bytes"]
assert len(parent["files"]) == 54
allowed_path = BASE / "data/development_videos.json"
index_path = BASE / "cache/native121/native_index.json"
assert sha(allowed_path) == "9cfc47ae2259a09e45fe62d9891cbbeafdbad6d6fca5eb9d58d8c54b28b32a5f"
assert sha(index_path) == "68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81"
allowed = set(load(allowed_path)["video_ids"])
clips = load(index_path)["clips"]
assert len(clips) == 121 and {x["source_video_id"] for x in clips} == allowed
media = []
for clip in clips:
    assert clip["source_video_id"] in allowed
    path = BASE / "cache/native121" / clip["path"]
    actual_sha = sha(path)
    assert actual_sha == clip["media_sha256"], clip["source_video_id"]
    media.append({"video_id": clip["source_video_id"], "bytes": path.stat().st_size, "sha256": actual_sha})
doc = {"completed": True, "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
       "parent_manifest_sha256": sha(parent_manifest), "runtime_manifest_sha256": sha(VERSION / "runtime_manifest.json"),
       "parent_files_verified_unchanged": 54, "runtime_files_exact_set": 57,
       "video_files_checked": len(media), "video_bytes": sum(x["bytes"] for x in media),
       "media": media, "protected_payloads_read": 0, "script_sha256": sha(Path(__file__))}
out = Path(sys.argv[1])
assert not out.exists(), "Refusing to replace prior seal"
out.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: v for k, v in doc.items() if k != "media"}))
