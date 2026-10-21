"""Copy hash-matched large assets into this new experiment; never edit sources."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT/"versions/v001/participant"
SOURCES = [
    Path("/mnt/storage/experiments/20261018_event_selector_integration/versions/v001/participant"),
    Path("/mnt/storage/experiments/20261018_runtime_opt_contact_pair/versions/runtime_v001/participant"),
    Path("/mnt/storage/participant"),
]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    manifest = json.loads((ROOT/"runtime_manifest.json").read_text())
    matches, missing = [], []
    for row in manifest["files"]:
        target = TARGET/row["path"]
        if target.is_file() and sha(target) == row["sha256"]:
            matches.append(dict(path=row["path"], source="uploaded"))
            continue
        if target.exists():
            raise ValueError("Uploaded path mismatch: "+str(target))
        source = next((root/row["path"] for root in SOURCES
                       if (root/row["path"]).is_file() and sha(root/row["path"]) == row["sha256"]), None)
        if source is None:
            missing.append(row["path"])
        else:
            matches.append(dict(path=row["path"], source=str(source)))
    (ROOT/"asset_copy_plan.json").write_text(json.dumps(dict(matches=matches,missing=missing),indent=2)+"\n")
    if missing:
        raise ValueError("Missing matching assets: "+str(missing))
    for row in matches:
        if row["source"] != "uploaded":
            target = TARGET/row["path"]
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(row["source"],target)
    for row in manifest["files"]:
        assert sha(TARGET/row["path"]) == row["sha256"]
    print(json.dumps(dict(status="passed",files=len(matches),large_assets_copied=sum(
        r["source"]!="uploaded" for r in matches))))

if __name__ == "__main__":
    main()
