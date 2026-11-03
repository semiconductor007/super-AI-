"""Stdlib exact manifest and safe whitelisted public15 package verification."""
import argparse
import json
from pathlib import Path
from public_heads_batch import sha, contained, verify_assets


def verify(root):
    root=Path(root).resolve()
    manifest=json.loads((root/"PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    if manifest["schema"]!="public15-heads-runtime-payload-v001" or manifest["contains_gt_event_file"] is not False:
        raise ValueError("Unexpected payload schema/GT content")
    seen=set()
    for row in manifest["files"]:
        p=contained(root,row["path"])
        if row["path"] in seen or not p.is_file() or sha(p)!=row["sha256"] or p.stat().st_size!=row["bytes"]:
            raise ValueError("Duplicate/changed payload member")
        seen.add(row["path"])
    actual={p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual!=seen|{"PAYLOAD_MANIFEST.json"}: raise ValueError("Extra/missing payload member")
    expected_fixed={"version/runtime_manifest.json","version/parent_runtime_manifest.json","input/manifest.json",
        "data/native_index.json","data/heads_runtime_protocol_v001.json","rules/AGENTS.md",
        "code/public_heads_batch.py","code/public_decode_preflight.py","code/check_public_payload.py"}
    runtime=json.loads((root/"version/runtime_manifest.json").read_text(encoding="utf-8"))
    index=json.loads((root/"data/native_index.json").read_text(encoding="utf-8"))
    expected=expected_fixed|{"version/participant/"+r["path"] for r in runtime["files"]}|{"input/"+c["path"] for c in index["clips"]}
    if seen!=expected or any("gt_public" in name or name.endswith(".engine") for name in seen):
        raise ValueError("Payload outside explicit runtime/public whitelist")
    protocol,index=verify_assets(root)
    if sha(root/"data/heads_runtime_protocol_v001.json")!=manifest["protocol_sha256"]:
        raise ValueError("Protocol seal differs")
    return dict(verified=True,files=len(seen),runtime_files=protocol["runtime_file_count"],parent_assets_unchanged=57,
        public_videos=15,native_frames=2109,protocol_sha256=manifest["protocol_sha256"],payload_manifest_sha256=sha(root/"PAYLOAD_MANIFEST.json"))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path)
    print(json.dumps(verify(p.parse_args().root),indent=2))
