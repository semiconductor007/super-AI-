"""Read-only verification after extracting this delivery."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / "交付清单.json").read_text("utf-8"))
for item in manifest["files"]:
    p = (root / item["path"]).resolve()
    if not p.is_relative_to(root):
        raise ValueError(item["path"])
    data = p.read_bytes()
    if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("File differs: " + item["path"])
print(json.dumps({"status": "passed", "files": len(manifest["files"]),
                  "runtime_files": manifest["runtime_files_verified"],
                  "note": "File identity only; no algorithm or runtime validation."}))
