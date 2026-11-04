"""Prepare one label-free native121 spatial evidence batch; no model/network use."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261103_heads_runtime_and_3d"
RESERVOIR = ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime"
BASE = "/mnt/storage/experiments/20261104_spatial_event_context/server_batches/spatial_v001"
MEDIA = "/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/research_foundation/input/native121"
WEIGHTS = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/reference_v001/bundle/version/participant/pingpang/participant/weights/public"
INPUT_HASHES = {
    "videos.json": "d6ded19c22b942e4206a2340e46c015fce663e193107400667c755bcff822a99",
    "observations.jsonl": "f1fab01e1c066f5c92a999a69daacf387361854bf2e39de3b94986bfe19b04eb",
}
PUBLIC = {
    "table": ("table_keypoints_b2.pt", "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df"),
    "lifting": ("uplifting_ours.pt", "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77"),
}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def save(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        raise ValueError("Preserve existing packet member: " + str(target))
    shutil.copyfile(source, target)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, default=EXP / "runs/packet_v001")
    a = ap.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / "bundle"
    for name, digest in INPUT_HASHES.items():
        if sha(RESERVOIR / name) != digest:
            raise ValueError("Frozen observation input changed: " + name)
        copy(RESERVOIR / name, bundle / "data" / name)
    videos = json.loads((RESERVOIR / "videos.json").read_text(encoding="utf-8"))["clips"]
    role_path = ROOT / "experiments/20261102_research_foundation/data/development_videos.json"
    allowed = json.loads(role_path.read_text(encoding="utf-8"))["video_ids"]
    if len(videos) != 121 or {v["clip_id"] for v in videos} != set(allowed) or len(allowed) != 121:
        raise ValueError("Video list differs from authorized development121")
    video_index = {v["clip_id"]: v for v in videos}
    centers = []
    counts = {v: 0 for v in video_index}
    with (RESERVOIR / "observations.jsonl").open(encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            vid = o["video_id"]
            v = video_index[vid]
            i = counts[vid]
            if o["input_frame"] != i or o["input_pts_seconds"] != v["pts_seconds"][i]:
                raise ValueError("Observation sequence identity differs")
            counts[vid] += 1
            if o["center_is_padding"]:
                if i != 0 or o["native_frame"] is not None or o["native_pts_seconds"] is not None:
                    raise ValueError("Padding is not a native observation")
                continue
            fid = o["native_frame"]
            if fid != i - 1 or o["native_pts_seconds"] != v["pts_seconds"][fid]:
                raise ValueError("Native center association differs")
            d = o["detection"]
            if d is not None and d["conf"] >= .75:
                centers.append(dict(candidate_id=f"{vid}:{fid}", video_id=vid, native_frame=fid,
                    native_pts_seconds=o["native_pts_seconds"], width=v["width"], height=v["height"],
                    center_observation=dict(input_frame=i, **d)))
    if sum(counts.values()) != 19778 or len(centers) != 17028 or any(counts[v] != video_index[v]["frame_count"] for v in counts):
        raise ValueError("Fixed all121 dense scope differs")
    with (bundle / "data/centers.jsonl").open("x", encoding="utf-8") as f:
        for row in centers:
            f.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
    media_rows = []
    for v in videos:
        local = ROOT / "experiments/20261102_research_foundation/cache/native121" / v["path"]
        if sha(local) != v["media_sha256"]:
            raise ValueError("Native media differs: " + v["clip_id"])
        media_rows.append(dict(video_id=v["clip_id"], media_path=MEDIA + "/" + v["path"],
                               media_sha256=v["media_sha256"], media_bytes=local.stat().st_size))
    for name, digest in PUBLIC.values():
        local = ROOT / "experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant/weights/z_auto" / name
        if sha(local) != digest:
            raise ValueError("Public source weight differs: " + name)
    plan = dict(schema="spatial_evidence_plan.v1", inputs={
        key: dict(path="data/" + filename, sha256=sha(bundle / "data" / filename))
        for key, filename in (("videos", "videos.json"), ("observations", "observations.jsonl"), ("centers", "centers.jsonl"))},
        videos=media_rows, weights={k: dict(path=WEIGHTS + "/" + v[0], sha256=v[1]) for k, v in PUBLIC.items()},
        expected=dict(videos=121, frames=19778, centers=17028), reference_policy="repair", timeout_seconds=1800,
        authorization=dict(development_list_sha256=sha(role_path), training=False, scoring=False,
            protected33=False, public15=False, official_default_changed=False),
        resources=dict(torch_threads=2, opencv_threads=1, registration_workers=1, lifting_batch=16),
        budgets=dict(table_calls_max=605, lifting_windows_max=17028),
        server_assets_status="historical paths; verify exact bytes before execution")
    save(bundle / "data/spatial_plan.json", plan)
    copy(EXP / "protocol.json", bundle / "data/protocol.json")
    copy(EXP / "code/server_spatial_batch.py", bundle / "code/server_spatial_batch.py")
    for name in ("reference_parent_io.py", "reference_bundle.py"):
        copy(PARENT / "code" / name, bundle / "code" / name)
    runtime = PARENT / "versions/reference_runtime_v001/participant/pingpang"
    for p in sorted(runtime.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc":
            copy(p, bundle / "version/participant/pingpang" / p.relative_to(runtime))
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    save(bundle / "PAYLOAD_MANIFEST.json", dict(schema="spatial_evidence_payload.v1", files=rows))
    archive = out / "spatial_payload.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for row in rows:
            z.write(bundle / row["path"], row["path"])
        z.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    cfg = dict(server_base=BASE, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
        verify_command=["python", "-B", "code/server_spatial_batch.py", "--bundle-root", ".", "--output", "../deploy_plan_only"],
        execute_command=["python", "-u", "-B", "bundle/code/server_spatial_batch.py", "--bundle-root", "bundle",
                         "--output", "runs/spatial_v001", "--execute"],
        status_paths=["runs/spatial_v001/batch_status.json"], timeout_seconds=1800)
    save(out / "job.json", cfg)
    receipt = dict(prepared_utc=datetime.now(timezone.utc).isoformat(), prepared=True, videos=121,
        frames=19778, dense_centers=17028, payload_members=len(rows), archive_bytes=cfg["archive_bytes"],
        archive_sha256=cfg["archive_sha256"], plan_sha256=sha(bundle / "data/spatial_plan.json"),
        protocol_sha256=sha(EXP / "protocol.json"), development_list_sha256=sha(role_path),
        media_bytes_verified=sum(r["media_bytes"] for r in media_rows), source_inputs=INPUT_HASHES,
        network_calls=0, training_runs=0, model_loads=0, GT_read=False, server_assets_live_verified=False)
    save(out / "preparation_receipt.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
