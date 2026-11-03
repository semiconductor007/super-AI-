"""Seal candidate-only numeric features separately from labels/IDs for fixed LOFO."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import traceback
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE = EXP / "versions/heads_2d_v001/participant/pingpang/participant/candidate_heads_2d_v001"
sys.path.insert(0, str(PACKAGE.parent.parent))
from participant.candidate_heads_2d_v001.normalization import validate

PROTOCOL = EXP / "data/head_training_protocol_v001.json"
PROTOCOL_SHA = "3d5ca284176a1c9f652e09da9aeeaf3f1f08bfc4ea4cd5bff29faa908153b033"
FEATURES = ROOT / "experiments/20261103_native_dual_evidence/runs/features_2d_v001"
FEATURE_MANIFEST_SHA = "dd52c321bac9394e9798eea4feee7208a89da35f0fd5a5d6c944465d9f8ec5a8"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
RESERVOIR_MANIFEST_SHA = "18c7105452349dda0cf2400f75b98e8bc625b73055fbdb9874a31c4be15494a2"
QUALIFICATIONS = {"table_contact": 0, "racket_hit": 1, "background_provisional": 2,
                  "reserved_boundary": -1, "excluded_unknown_center": -1, "excluded_table_racket_overlap": -1}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def lines(path):
    return [json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines()]


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False, allow_nan=False)+"\n" for r in rows), encoding="utf-8")


def relative(base, name):
    p = Path(name)
    require(not p.is_absolute() and ".." not in p.parts, "Unsafe relative artifact path")
    out = (base / p).resolve()
    require(out.is_relative_to(base.resolve()), "Artifact escaped root")
    return out


def own_sources():
    return [PROTOCOL, *sorted(PACKAGE.glob("*.py")),
            *(EXP / "code" / n for n in ("build_head_dataset.py", "train_2d_heads.py", "check_head_pipeline.py"))]


def checked_sources(base, manifest_hash, names):
    manifest = base / "manifest.json"
    require(sha(manifest) == manifest_hash, "Upstream manifest changed")
    records = {r["path"]: r for r in load(manifest)["files"]}
    paths = {"manifest": manifest}
    for name in names:
        p = relative(base, name)
        require(sha(p) == records[name]["sha256"] and p.stat().st_size == records[name]["bytes"], "Upstream artifact changed: "+name)
        paths[name] = p
    return paths


def validate_folds(folds, groups):
    families = sorted(set(groups.values()))
    require(len(groups) == 121 and len(families) == 10 and len(folds) == 10, "121/10 fold scope differs")
    require([f["held_out_family"] for f in folds] == families, "Fold order differs")
    seen = set()
    for i, fold in enumerate(folds):
        tr, ho = set(fold["train_video_ids"]), set(fold["held_out_video_ids"])
        require(fold["fold_id"] == i and len(tr) == len(fold["train_video_ids"]) and len(ho) == len(fold["held_out_video_ids"]), "Duplicate fold identity")
        require(not tr & ho and tr | ho == set(groups), "Video fold leakage/incomplete coverage")
        require(ho == {v for v, g in groups.items() if g == fold["held_out_family"]}, "Source family crosses train/heldout")
        require(not seen & ho, "Repeated heldout video")
        seen |= ho
    require(seen == set(groups), "Incomplete heldout videos")


def source_inventory():
    require(sha(PROTOCOL) == PROTOCOL_SHA, "Training protocol changed")
    feature = checked_sources(FEATURES, FEATURE_MANIFEST_SHA, ["features_2d.npz", "metadata/candidate_index.jsonl"])
    reservoir = checked_sources(RESERVOIR, RESERVOIR_MANIFEST_SHA, ["training/center_targets.jsonl", "training/timeline.json",
        "runtime/candidates.jsonl", "runtime/videos.json", "metadata/candidate_membership.jsonl",
        "metadata/video_groups.json", "splits/lofo_by_video.json", "source/verified_inputs.json"])
    paths = {"features/"+k: p for k, p in feature.items()} | {"reservoir/"+k: p for k, p in reservoir.items()}
    upstream = {r["name"]: r for r in load(reservoir["source/verified_inputs.json"])}
    for key in ("development_ids", "protected_ids"):
        p = relative(ROOT, upstream[key]["path"])
        require(sha(p) == upstream[key]["sha256"], "Authorized ID manifest changed")
        paths[key] = p
    return paths


def build(output, checks):
    paths = source_inventory()
    check = load(checks)
    require(check["passed"] is True and check["optimizer_updates"] == 0, "Synthetic-only checks missing/failed")
    for p in own_sources():
        require(check["sources_sha256"][p.relative_to(EXP).as_posix()] == sha(p), "Checks refer to different local source")
        paths["own/"+p.relative_to(EXP).as_posix()] = p
    paths["pipeline_checks"] = checks
    before = {k: sha(p) for k, p in paths.items()}
    allowed, protected = set(load(paths["development_ids"])["video_ids"]), set(load(paths["protected_ids"])["video_ids"])
    require(len(allowed) == 121 and len(protected) == 33 and not allowed & protected, "121/33 authorization gate")
    groups = load(paths["reservoir/metadata/video_groups.json"])
    videos = {v["clip_id"]: v for v in load(paths["reservoir/runtime/videos.json"])["clips"]}
    timeline = {v["clip_id"]: v for v in load(paths["reservoir/training/timeline.json"])["clips"]}
    require(set(groups) == set(videos) == set(timeline) == allowed, "Timeline/native/group ID scope differs")
    folds = load(paths["reservoir/splits/lofo_by_video.json"])["folds"]
    validate_folds(folds, groups)
    metadata = lines(paths["features/metadata/candidate_index.jsonl"])
    candidates = {r["candidate_id"]: r for r in lines(paths["reservoir/runtime/candidates.jsonl"])}
    targets = {r["candidate_id"]: r for r in lines(paths["reservoir/training/center_targets.jsonl"])}
    membership = {r["candidate_id"]: r for r in lines(paths["reservoir/metadata/candidate_membership.jsonl"])}
    require(len(metadata) == len(candidates) == len(targets) == len(membership) == 921, "Candidate/source cardinality differs")
    require({r["candidate_id"] for r in metadata} == set(candidates) == set(targets) == set(membership), "Candidate ID join differs")
    with np.load(paths["features/features_2d.npz"], allow_pickle=False) as z:
        sequence, summary = z["sequence_2d"].copy(), z["summary_2d"].copy()
        validate(sequence, "tcn"); validate(summary, "mlp")
        require(sequence.shape == (921, 15, 23) and summary.shape == (921, 27), "Numeric feature shape differs")
        require(np.array_equal(summary[:, :23], sequence[:, 7, :]), "Summary/sequence center mismatch")
        ys, index, label_rows = [], [], []
        for i, row in enumerate(metadata):
            cid, vid = row["candidate_id"], row["video_id"]
            require(row["row_index"] == i and vid in allowed and vid not in protected and row["camera_family"] == groups[vid], "Feature row ID/family mismatch")
            c, t, v, tl = candidates[cid], targets[cid], videos[vid], timeline[vid]
            fid = c["native_frame"]
            require(c["video_id"] == t["video_id"] == vid and t["native_frame"] == fid and cid == f"{vid}:{fid}", "Center labels shifted")
            require(v["pts_seconds"] == tl["pts_seconds"] and v["media_sha256"] == tl["media_sha256"] and v["frame_count"] == tl["frame_count"], "Timeline source identity mismatch")
            require(z["center_native_frame"][i] == z["slot_native_frames"][i, 7] == fid and
                    z["center_pts_seconds"][i] == z["slot_pts_seconds"][i, 7] == c["native_pts_seconds"] == v["pts_seconds"][fid], "Native center/PTS mismatch")
            for j, sf in enumerate(z["slot_native_frames"][i]):
                observed = bool(z["mask_observed"][i, j])
                require(observed == bool(sequence[i, j, 0]), "Observed input mask mismatch")
                if observed:
                    require(0 <= sf < v["frame_count"] and z["slot_pts_seconds"][i, j] == v["pts_seconds"][sf], "Real slot PTS/frame mismatch")
                else:
                    require(sf == -1 and z["slot_pts_seconds"][i, j] == 0 and np.all(sequence[i, j] == 0), "Missing slot became real data")
            q = t["frozen_center_qualification"]
            require(q["clip_id"] == vid and q["native_frame"] == fid and q["raw_input_frame"] == fid+1 and
                    q["raw_detection_source_frame"] == fid and q["native_pts_seconds"] == c["native_pts_seconds"], "Frozen qualification mapping differs")
            require(q["qualification"] in QUALIFICATIONS and t["center_target"] == QUALIFICATIONS[q["qualification"]] and
                    t["center_training_eligible"] == (t["center_target"] >= 0), "Frozen target class/eligibility differs")
            y = t["center_target"]
            if y >= 0:
                states = [p["state"] for p in tl["partition"] if p["frame_interval"][0] <= fid <= p["frame_interval"][1]]
                kinds = {e["kind"] for e in tl["events"] if e["frame_interval"][0] <= fid <= e["frame_interval"][1]}
                require(states == ["evaluable"] and not q["boundary_flags"], "Qualified center has unknown/reserved supervision")
                require(kinds == ({"table_contact"} if y == 0 else {"racket_hit"} if y == 1 else set()), "Target differs from accepted interval membership")
            ys.append(y)
            index.append({"row_index": i, "candidate_id": cid, "video_id": vid, "native_frame": fid,
                          "native_pts_seconds": c["native_pts_seconds"], "camera_family": groups[vid],
                          "p1_parent_member": membership[cid]["p1_parent_member"]})
            label_rows.append({"row_index": i, "candidate_id": cid, "qualification": q["qualification"],
                               "meaning": "candidate interval-membership type; not unique exact event frame"})
    require(Counter(ys) == Counter({0: 472, 1: 169, 2: 117, -1: 163}), "Frozen label counts differ")
    require(sum(r["p1_parent_member"] for r in index) == 799, "Parent membership count differs")
    y = np.asarray(ys, dtype=np.int64)
    for fold in folds:
        fold["held_out_rows"] = [r["row_index"] for r in index if r["camera_family"] == fold["held_out_family"]]
        fold["train_rows"] = {k: [r["row_index"] for r in index if r["camera_family"] != fold["held_out_family"] and 0 <= ys[r["row_index"]] < n]
                              for k, n in (("tcn", 2), ("mlp", 3))}
        for kind, n in (("tcn", 2), ("mlp", 3)):
            require(set(y[fold["train_rows"][kind]].tolist()) == set(range(n)), "Training fold lacks a required class")
    (output / "runtime").mkdir(parents=True)
    (output / "training").mkdir()
    np.savez_compressed(output / "runtime/features.npz", sequence_2d=sequence, summary_2d=summary)
    np.savez_compressed(output / "training/targets.npz", y=y, tcn_eligible=(y >= 0) & (y < 2), mlp_eligible=y >= 0)
    jsonl(output / "metadata/index.jsonl", index)
    jsonl(output / "training/qualification.jsonl", label_rows)
    save(output / "splits/folds.json", {"folds": folds, "video_groups": groups})
    for p in own_sources():
        dest = output / "source" / p.relative_to(EXP)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(p, dest)
    require(before == {k: sha(p) for k, p in paths.items()}, "Inputs changed during dataset preparation")
    save(output / "input_receipt.json", {"inputs": {k: {"path": str(p), "sha256": before[k]} for k, p in paths.items()}})
    summary_doc = {"candidate_rows": 921, "parent_members": 799, "tcn_eligible": 641, "mlp_eligible": 758,
                   "excluded": 163, "folds": 10, "protocol_sha256": PROTOCOL_SHA, "model_calls": 0,
                   "optimizer_updates": 0, "GT_derived_input_masks": False, "runtime_npz_keys": ["sequence_2d", "summary_2d"]}
    save(output / "summary.json", summary_doc)
    files = [{"path": p.relative_to(output).as_posix(), "sha256": sha(p), "bytes": p.stat().st_size}
             for p in sorted(output.rglob("*")) if p.is_file() and p.name not in ("run_status.json", "manifest.json")]
    save(output / "manifest.json", {"schema": "candidate_head_dataset.v1", "protocol_sha256": PROTOCOL_SHA, "files": files})
    return summary_doc


def verify_dataset(path):
    manifest = load(path / "manifest.json")
    require(manifest["protocol_sha256"] == PROTOCOL_SHA == sha(PROTOCOL), "Sealed dataset/protocol mismatch")
    for r in manifest["files"]:
        p = relative(path, r["path"])
        require(sha(p) == r["sha256"] and p.stat().st_size == r["bytes"], "Sealed dataset artifact changed: "+r["path"])
    for p in own_sources():
        require(sha(p) == sha(path / "source" / p.relative_to(EXP)), "Runtime/trainer/check source changed after dataset seal")
    with np.load(path / "runtime/features.npz", allow_pickle=False) as z:
        require(set(z.files) == {"sequence_2d", "summary_2d"}, "Labels or identity leaked into runtime NPZ")
    return manifest


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--checks", type=Path, required=True)
    a = ap.parse_args()
    require(not a.output.exists(), "Preserve existing dataset run")
    a.output.mkdir(parents=True)
    status = {"completed": False, "exit_code": 1, "started_utc": datetime.now(timezone.utc).isoformat(), "argv": sys.argv}
    try:
        summary_doc = build(a.output, a.checks)
        verify_dataset(a.output)
        status.update(completed=True, exit_code=0, manifest_sha256=sha(a.output / "manifest.json"))
        print(json.dumps(summary_doc))
    except BaseException:
        status["traceback"] = traceback.format_exc()
        print(status["traceback"])
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save(a.output / "run_status.json", status)
    return status["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
