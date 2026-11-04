"""Freeze the CPU-worker ABBA protocol and a small exact-source delta; no model/network."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
OLD = WORK / "experiments/20261103_heads_runtime_and_3d/runs/runtime_public_payload_v001/fresh_unpack"
VERSION = EXP / "versions/heads_worker_v001"
SOURCE_SERVER = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/public_v001/bundle"
TARGET_SERVER = "/mnt/storage/experiments/20261104_heads_worker_cost/server_batches/cost_v001"
OLD_SHA = "6f4a879831f46ef6c7be38bf782e5722597e55283c1cd165e8b00e41106322c22"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    if sha(OLD / "PAYLOAD_MANIFEST.json") != OLD_SHA:
        raise ValueError("Previous public payload manifest differs")
    old_rows = {r["path"]: r for r in json.loads((OLD / "PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))["files"]}
    runtime_manifest = VERSION / "runtime_manifest.json"
    runtime_rows = json.loads(runtime_manifest.read_text(encoding="utf-8"))["files"]
    if any((VERSION / "participant" / r["path"]).stat().st_size != r["bytes"] or
           sha(VERSION / "participant" / r["path"]) != r["sha256"] for r in runtime_rows):
        raise ValueError("Candidate runtime differs from its seal")
    protocol = dict(schema="heads_worker_cost_protocol.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        purpose="Engineering-equivalent cost comparison only; no new model/accuracy claim",
        arm_order=["A1", "B1", "B2", "A2"], entries={"A": "participant.heads_joint:Solution", "B": "participant.heads_worker_joint:Solution"},
        runs_per_arm=2, score_atol=1e-7, score_rtol=1e-6, GT_read=False, training_runs=0, scoring_runs=0,
        source_payload_manifest_sha256=OLD_SHA, source_server_bundle=SOURCE_SERVER,
        runtime_manifest_sha256=sha(runtime_manifest),
        helper_source_sha256={"code/worker_cost_batch.py": sha(EXP / "code/worker_cost_batch.py")},
        protected33_used=False, official_files_changed=False, new_event_rules=False,
        inputs="Same exposed public15 / 2109 native frames in previous immutable bundle, no GT",
        equivalence="A1 reference; A2/B1/B2 must preserve full events/raw observations/native PTS/features/all flags/release frames exactly; probability absolute+relative tolerance fixed before GPU execution",
        timing={"primary": "Direct complete run.py process wall including startup, prepare, worker startup, all frames and atexit worker cleanup",
                "secondary": "Official infer, prepare, total and per-video decode/solution/write; worker forward and IPC/startup/shutdown/CPU self-receipts where available",
                "resources": "Same one-second process-tree RSS (including worker) and device-wide GPU sampler; worker CPU counters separate; no claim exact peak/whole-parent CPU cost",
                "comparison": "Two matched runs per arm in ABBA order; descriptive paired measurements, not statistical significance or stable cross-environment speed guarantee",
                "preflight": "One shared complete native-RGB/PTS decoder preflight and one cached-engine deserialize preflight, excluded from each arm but included in batch wall",
                "diagnostics": "Both arms retain actual raw/decision receipts inside timed run; extra worker diagnostics and cleanup counted"},
        budgets={"per_arm_seconds": 300, "whole_launcher_seconds": 1800, "kill_grace_seconds": 30,
                 "decode_preflight_seconds": 600, "engine_preflight_seconds": 120},
        failure="Reject first failed identity/exit/format/coverage/equivalence/worker-cleanup gate, preserve run, no automatic retry or silent fallback",
        engine_policy="Identical existing TRT cache copied per arm. Unchanged framework can begin rebuilding before asynchronous log-triggered rejection; build/fallback results are never accepted.")
    bundle = output / "bundle"
    (bundle / "code").mkdir(parents=True)
    shutil.copyfile(EXP / "code/worker_cost_batch.py", bundle / "code/worker_cost_batch.py")
    save_new(bundle / "data/worker_cost_protocol_v001.json", protocol)
    (bundle / "version").mkdir()
    shutil.copyfile(runtime_manifest, bundle / "version/runtime_manifest.json")
    shutil.copytree(VERSION / "participant", bundle / "version/participant")
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    save_new(bundle / "PAYLOAD_MANIFEST.json", dict(schema="heads_worker_cost_payload.v1", files=rows))
    reuse, upload = [], []
    for row in rows:
        previous = old_rows.get(row["path"])
        if previous and all(previous[k] == row[k] for k in ("bytes", "sha256")):
            reuse.append(dict(**row, source_path=row["path"]))
        else:
            upload.append(row)
    if len(reuse) != 73 or any(not r["path"].startswith("version/participant/") for r in reuse):
        raise ValueError("Expected precisely 73 unchanged parent assets")
    archive = output / "worker_delta_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as z:
        for row in upload:
            z.write(bundle / row["path"], row["path"])
        z.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    spec = dict(schema="heads_worker_cost_delta.v1", old_server_root=SOURCE_SERVER, new_server_root=TARGET_SERVER,
                old_manifest_sha256=OLD_SHA, new_manifest_sha256=sha(bundle / "PAYLOAD_MANIFEST.json"),
                delta_bytes=archive.stat().st_size, delta_sha256=sha(archive), reuse=reuse, upload=upload,
                new_member_count=len(rows), delta_local_path=archive.relative_to(WORK).as_posix(),
                protocol_sha256=sha(bundle / "data/worker_cost_protocol_v001.json"),
                runtime_manifest_sha256=sha(runtime_manifest))
    save_new(output / "delta_spec_v001.json", spec)
    save_new(output / "preparation_receipt.json", dict(prepared=True, model_runs=0, network_calls=0, GT_read=False,
        reused_files=len(reuse), uploaded_files=len(upload), delta_bytes=spec["delta_bytes"],
        protocol_sha256=spec["protocol_sha256"], runtime_manifest_sha256=spec["runtime_manifest_sha256"],
        new_payload_manifest_sha256=spec["new_manifest_sha256"], delta_sha256=spec["delta_sha256"]))
    print(json.dumps(dict(output=str(output), reused=len(reuse), uploaded=len(upload), delta_bytes=spec["delta_bytes"])))


if __name__ == "__main__":
    main()
