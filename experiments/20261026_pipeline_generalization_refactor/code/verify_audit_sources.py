"""Verify runtime identity and data-ID boundaries; read no labels or video payloads."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--team-intake", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    exp = a.workspace / "experiments"
    manifest_path = exp / "20261021_static_revisit/runtime_manifest.json"
    base = exp / "20261021_static_revisit/versions/v001/participant"
    manifest = read(manifest_path)
    verified, failures = [], []
    for r in manifest["files"]:
        f = base / r["path"]
        if not f.is_file() or sha(f) != r["sha256"]:
            failures.append(r["path"])
        else:
            verified.append(r["path"])
    split_path = a.team_intake / "linked_sources/train88_camera_group_split.json"
    allowed = set(read(split_path)["allowed_video_ids"])
    protected_path = exp / "20261021_evaluation_freeze/protected_videos.json"
    protected_doc = read(protected_path)
    # Only ID lists: no labels, outputs or old protected-set error analysis.
    protected = set(protected_doc["original_development"] + protected_doc["original_confirmation"])
    selected_path = a.team_intake / "linked_sources/frozen_selection.json"
    selected = read(selected_path)["videos"]
    selected_ids = {r["video_id"] for r in selected}
    result = dict(schema="generalization_audit_source_check.v1",
        runtime_manifest_sha256=sha(manifest_path), runtime_files=len(verified), failures=failures,
        allowed88_sha256=sha(split_path), protected_id_manifest_sha256=sha(protected_path),
        selected_training15_sha256=sha(selected_path), allowed_count=len(allowed),
        protected_count=len(protected), selected_count=len(selected_ids),
        allowed_protected_overlap=sorted(allowed & protected),
        selected_outside_allowed=sorted(selected_ids - allowed),
        selected_metadata=[dict(video_id=r["video_id"], clip_id=r["clip_id"], family=r["family"],
            width=r["native_width"], height=r["native_height"], frames=r["native_frames"],
            source_sha256=r["source_sha256"]) for r in selected],
        labels_read=False, video_payloads_read=False, model_execution=False)
    result["passed"] = (not failures and len(verified) == 156 and len(allowed) == 88 and
        len(protected) == 66 and not allowed & protected and len(selected_ids) == 15 and
        selected_ids <= allowed)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("w", encoding="utf8", newline="\n") as output:
        output.write(json.dumps(result, ensure_ascii=False, indent=2)+"\n")
    print(json.dumps({k:result[k] for k in ("passed", "runtime_files", "failures", "allowed_count", "protected_count", "selected_count")}))
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
