"""Freeze label-free native121 evidence identities and the first 10-video smoke.

Smoke choice is lexical first video in each pre-existing source family. This
planner hashes media but never decodes video, loads a model or reads labels.
"""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
RESERVOIR = "experiments/20261103_dual_path_rebuild/runs/reservoir_v001"
RESERVOIR_MANIFEST_SHA = "18c7105452349dda0cf2400f75b98e8bc625b73055fbdb9874a31c4be15494a2"
NATIVE_ROOT = "experiments/20261102_research_foundation/cache/native121"
SOURCE_FILES = {
    "videos": ("runtime/videos.json", "d6ded19c22b942e4206a2340e46c015fce663e193107400667c755bcff822a99", "data/videos.json"),
    "observations": ("runtime/observations.jsonl", "f1fab01e1c066f5c92a999a69daacf387361854bf2e39de3b94986bfe19b04eb", "data/observations.jsonl"),
    "candidates": ("runtime/candidates.jsonl", "e0dbd1d60404107e3afcc70c255a30fb046daafdbdfc84631dbd31be578c6e43", "data/candidates.jsonl"),
    "groups": ("metadata/video_groups.json", "573693a25851807a3595525327b5335614beaa5c990507b769c45273389fcc02", "data/video_groups.json"),
    "raw_ball": ("raw/probe_raw_ball.jsonl", "24921f813a3b376a937e9d83775fa88798947cd55083f5167caf5bd8e58cad9f", "data/probe_raw_ball.jsonl"),
}
PUBLIC_WEIGHTS = {
    "table_keypoints_b2.pt": "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df",
    "uplifting_ours.pt": "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77",
}
WEIGHTS_ROOT = "experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant/weights/z_auto"
SMOKE_IDS = ["00_001", "01_001", "05_001", "06_001", "10_001", "13_001", "17_001", "19_001", "21_001", "22_001"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def relative(value):
    path = PurePosixPath(value)
    require(not path.is_absolute() and ".." not in path.parts and ":" not in value and "\\" not in value
            and str(path) == value, "Unsafe or noncanonical relative path")
    return path


def contained(root, value):
    relative(value)
    target = (Path(root) / value).resolve()
    require(target.is_relative_to(Path(root).resolve()), "Path escapes contained root")
    return target


def smoke_ids(groups):
    return [min(v for v, group in groups.items() if group == family)
            for family in sorted(set(groups.values()))]


def plan(root):
    reservoir = root / RESERVOIR
    require(sha(reservoir / "manifest.json") == RESERVOIR_MANIFEST_SHA, "Reservoir manifest changed")
    manifest = {r["path"]: r for r in load(reservoir / "manifest.json")["files"]}
    sources = {}
    for name, (rel, digest, dest) in SOURCE_FILES.items():
        source = reservoir / rel
        require(manifest[rel]["sha256"] == digest == sha(source), "Reservoir source SHA differs: " + name)
        sources[name] = {"local_path": (Path(RESERVOIR) / rel).as_posix(), "bundle_path": dest,
                         "sha256": digest, "bytes": source.stat().st_size}
    videos = load(root / sources["videos"]["local_path"])["clips"]
    groups = load(root / sources["groups"]["local_path"])
    by_id = {v["clip_id"]: v for v in videos}
    require(len(videos) == len(by_id) == len(groups) == 121 and set(by_id) == set(groups), "Allowed121 identity gate")
    require(len(set(groups.values())) == 10 and smoke_ids(groups) == SMOKE_IDS, "Frozen lexical smoke identity differs")
    candidates = [json.loads(line) for line in (root / sources["candidates"]["local_path"]).read_text(encoding="utf-8").splitlines()]
    require(len(candidates) == len({c["candidate_id"] for c in candidates}) == 921, "Candidate count/duplicates")
    require({c["video_id"] for c in candidates} <= set(by_id), "Candidate outside121")
    counts = Counter(c["video_id"] for c in candidates)
    rows = []
    for vid in sorted(by_id):
        v = by_id[vid]
        media = contained(root / NATIVE_ROOT, v["path"])
        require(media.is_file() and sha(media) == v["media_sha256"], "Native media identity differs: " + vid)
        n = v["frame_count"]
        require(len(v["pts_seconds"]) == n, "Native PTS length differs")
        refs = list(dict.fromkeys([n // 2, n // 4, 3 * n // 4, 0, n - 1]))
        rows.append({"video_id": vid, "camera_family": groups[vid], "width": v["width"], "height": v["height"],
                     "frame_count": n, "media_sha256": v["media_sha256"], "media_bytes": media.stat().st_size,
                     "local_media_path": (Path(NATIVE_ROOT) / v["path"]).as_posix(),
                     "bundle_media_path": "input/" + v["path"], "reference_frame_priority": refs,
                     "reference_attempt_upper_bound": len(refs), "candidate_windows_upper_bound": counts[vid],
                     "selected_for_first_smoke": vid in SMOKE_IDS})
    require(sum(v["frame_count"] for v in rows) == 19778, "Native frame total differs")
    selected = [v for v in rows if v["selected_for_first_smoke"]]
    require(sum(v["frame_count"] for v in selected) == 3080 and sum(v["candidate_windows_upper_bound"] for v in selected) == 143,
            "Smoke bounds differ")
    weights = []
    for filename, digest in PUBLIC_WEIGHTS.items():
        p = root / WEIGHTS_ROOT / filename
        require(sha(p) == digest, "Author-public weight identity differs")
        weights.append({"local_path": (Path(WEIGHTS_ROOT) / filename).as_posix(),
                        "bundle_path": "version/participant/pingpang/participant/weights/public/" + filename,
                        "sha256": digest, "bytes": p.stat().st_size})
    return {"schema": "native_dual_evidence_plan.v1", "created_utc": datetime.now(timezone.utc).isoformat(),
            "selection": "Lexical first allowed video in each of the ten existing source families; no labels or scores read",
            "planned_videos": 121, "planned_frames": 19778, "planned_candidates": 921,
            "execute_scope": "smoke10_only", "smoke_video_ids": SMOKE_IDS,
            "smoke_bounds": {"videos": 10, "frames": 3080, "reference_attempts": 50, "candidate_windows": 143,
                             "media_bytes": sum(v["media_bytes"] for v in selected)},
            "all121_bounds": {"reference_attempts": sum(v["reference_attempt_upper_bound"] for v in rows), "candidate_windows": 921},
            "remaining_videos_not_authorized_for_this_batch": 111, "automatic_expansion": False,
            "source_reservoir_manifest_sha256": RESERVOIR_MANIFEST_SHA, "source_data": sources, "videos": rows,
            "public_weights": weights,
            "runtime_api": "participant.native_dual_evidence_v001.evidence.extract_video",
            "runtime_model_api": "participant.native_dual_evidence_v001.models.PublicModels",
            "fixed_resources": {"device": "cuda:0", "lifting_batch_size": 16, "registration_workers": 1,
                                "cv_threads": 1, "torch_threads": 2, "outer_timeout_seconds": 1200, "kill_grace_seconds": 30},
            "frame_contract": "Full original CPU/PyAV sequential RGB24 decode, zero-based IDs, actual native PTS; no resampling, no FPS admission gate, no second ch1 shift",
            "rgb_provenance_limit": "Per-frame RGB hashes are newly recorded. Legacy raw detector probe has no frozen RGB hash; same media/CPU-PyAV decode path/PTS/dimensions links provenance but does not prove old and new decoded RGB byte equality.",
            "unknown_policy": "Keep every candidate with explicit unknown reasons; all-unknown video is a valid smoke outcome and never replaced",
            "scope_limits": {"labels_uploaded": False, "GT_read": False, "old_E06_or_head_weights": False,
                             "event_outputs": False, "scoring": False, "training": False, "automatic_reruns": False},
            "cost_limit": "True speed, resource demand and 3D unavailable fraction are unknown until smoke; no forecasted throughput claim"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace-root", type=Path, default=ROOT)
    ap.add_argument("--run-name", default="plan_v001")
    a = ap.parse_args()
    require(a.run_name.startswith("plan_") and Path(a.run_name).name == a.run_name, "Use a simple plan_* run name")
    run = EXP / "runs" / a.run_name
    run.mkdir(parents=True, exist_ok=False)
    target = EXP / "data/evidence_plan_v001.json"
    start = time.perf_counter()
    receipt = {"completed": False, "exit_code": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
               "argv": sys.argv, "code_sha256": sha(Path(__file__)), "model_runs": 0, "labels_read": False, "ssh": 0}
    try:
        require(not target.exists(), "Preserve existing frozen evidence plan")
        document = plan(a.workspace_root.resolve())
        save(target, document)
        save(run / "evidence_plan_v001.json", document)
        shutil.copyfile(Path(__file__), run / "build_evidence_plan.py")
        receipt.update(completed=True, exit_code=0, plan_sha256=sha(target), smoke_bounds=document["smoke_bounds"])
        print(json.dumps({"plan_sha256": receipt["plan_sha256"], "smoke_ids": SMOKE_IDS, "bounds": document["smoke_bounds"]}))
    except BaseException as error:
        receipt.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        print(receipt["traceback"])
    finally:
        receipt.update(wall_seconds=time.perf_counter() - start, finished_utc=datetime.now(timezone.utc).isoformat())
        save(run / "receipt.json", receipt)
        (run / "exit_code.txt").write_text(str(receipt["exit_code"]) + "\n", encoding="ascii")
    return receipt["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
