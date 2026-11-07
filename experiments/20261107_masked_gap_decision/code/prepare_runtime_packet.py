"""Seal two public15 runtime arms from the frozen dense packet and gap release."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PRIOR = ROOT / "experiments/20261105_coverage_aware_events/runs/packet_v001/bundle"
PRIOR_MANIFEST_SHA = "af9a6a0d474d7352409c50a13901575fb38248a254571fb5c01a59b0bcb573bb"
PRIOR_PLAN_SHA = "bde375e60fba9208c6d6f81baf47f0d3c2861f85628ad85be604280c565eb2b7"
VERSION = EXP / "versions/runtime_v001/participant"
INNER = VERSION / "pingpang/participant"
SERVER_BASE = "/mnt/storage/experiments/20261107_masked_gap_decision/server_batches/public15_v001"
sys.path.insert(0, str(PRIOR / "code"))
from public_heads_batch import IDS, ENGINE_SHA, exact, sha, save
from server_gap_batch import ARMS, MODE, verify_assets


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/packet_v001")
    parser.add_argument("--runtime-receipt", type=Path, default=EXP / "analysis/runtime_replay_v001.json")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing packet output")
    exact(PRIOR / "PAYLOAD_MANIFEST.json", PRIOR_MANIFEST_SHA)
    exact(PRIOR / "data/full_runtime_plan.json", PRIOR_PLAN_SHA)
    inventory, prior_plan = read(PRIOR / "PAYLOAD_MANIFEST.json"), read(PRIOR / "data/full_runtime_plan.json")
    if prior_plan["engine"]["sha256"] != ENGINE_SHA or prior_plan["video_ids"] != IDS:
        raise ValueError("Frozen detector or public15 input identity differs")
    fit_path = EXP / "analysis/deployment_v001.json"
    fit = read(fit_path)
    model = EXP / "weights/masked_gap_v001/model.json"
    if (not fit["completed"] or fit["training_runs"] != 1 or fit["epochs"] != 200
            or fit["evaluations"] != 0 or fit["protected33_used"] or fit["public15_used"]):
        raise ValueError("Deployment fit differs from fixed training protocol")
    exact(model, fit["weights_sha256"])
    local_model = INNER / "weights/masked_gap_v001/model.json"
    if local_model.exists():
        exact(local_model, fit["weights_sha256"])
    replay = read(args.runtime_receipt)
    if (not replay["passed"] or replay["replay"]["videos"] != 121
            or replay["replay"]["natural_proposals"] != 116
            or not replay["replay"]["class_frame_pts_xy_and_probabilities_match"]
            or not replay["replay"]["all_original_event_fields_preserved"]
            or not replay["checks"]["deployment_file_loaded"]
            or replay["input_sha256"]["deployment_weights"] != fit["weights_sha256"]):
        raise ValueError("Runtime replay has not passed")
    for name, digest in replay["source_sha256"].items():
        exact(ROOT / name, digest)

    files = {}
    for row in inventory["files"]:
        name = row["path"]
        if (name.startswith(("version/participant/", "input/"))
                or name in ("code/public_heads_batch.py", "code/server_dense_batch.py", "data/native_index.json")):
            source = PRIOR / name
            exact(source, row["sha256"])
            files[name] = source
    for package in ("masked_gap_v001", "gap_contact_v001"):
        sources = [p for p in sorted((INNER / package).rglob("*"))
                   if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"]
        if not sources or not (INNER / package / "__init__.py").is_file():
            raise ValueError("Runtime package missing: " + package)
        for source in sources:
            name = "version/participant/" + source.relative_to(VERSION).as_posix()
            if name in files:
                raise ValueError("New package collides with frozen control")
            exact(source, replay["source_sha256"][source.relative_to(ROOT).as_posix()])
            files[name] = source
    model_member = "version/participant/pingpang/participant/weights/masked_gap_v001/model.json"
    files[model_member] = model
    files["code/server_gap_batch.py"] = EXP / "code/server_gap_batch.py"
    files["rules/AGENTS.md"] = ROOT / "AGENTS.md"
    files["data/deployment_receipt.json"] = fit_path
    # The detailed development replay stays local. The packet records its hash
    # without adding development labels, observations, or prediction caches.
    base_heads = prior_plan["head_assets"]["DENSE_UNION"]
    plan = dict(schema="masked_gap_public15.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS, arm_order=list(ARMS), decoder="gpu", runs_per_arm=1, video_ids=IDS,
        expected=dict(videos=15, frames=2109), head_assets={arm: base_heads for arm in ARMS},
        masked_gap_asset=dict(path=model_member, sha256=fit["weights_sha256"], decision_mode=MODE),
        engine=prior_plan["engine"], per_arm_seconds=600, launcher_seconds=1800,
        estimated_open_minutes=[10, 15],
        estimate_basis="Two public15 GPU runs plus preflight, transfer and collection; estimate, not guarantee",
        model_runs=2, training_runs=0, GT_read=False, protected33_used=False,
        spatial_models_loaded=False, inputs="Exposed official public15 regression, not independent evaluation",
        timing=dict(primary="Official inference FPS and prepare/infer/total; process wall separately",
            stages="Original dense/window timing and masked-gap local proposal/classification receipts",
            resources="Existing process-tree RSS and GPU0 samples", comparison="Single fixed order, no repeatability claim"),
        failure="Preserve failure evidence and stop; no automatic retry",
        official_parent_manifest_sha256=prior_plan["official_parent_manifest_sha256"],
        official_parent_files=prior_plan["official_parent_files"],
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA,
        frozen_control_runtime_plan_sha256=PRIOR_PLAN_SHA,
        deployment_receipt_sha256=sha(fit_path), runtime_replay_receipt_sha256=sha(args.runtime_receipt),
        new_runtime_source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for name, p in files.items()
                                  if name.startswith("version/") and p.is_relative_to(VERSION)})
    args.output.mkdir(parents=True)
    bundle = args.output / "bundle"
    for name, source in files.items():
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle / "data/full_runtime_plan.json", plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    new_inventory = dict(schema="masked_gap_packet.v1", files=rows,
        external_assets=inventory["external_assets"], GT_event_files=False, public_videos=15,
        protected33_used=False, frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA)
    save(bundle / "PAYLOAD_MANIFEST.json", new_inventory)
    verify_assets(bundle, allow_missing_external=True)
    archive = args.output / "masked_gap_public15_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as stream:
        for row in rows:
            stream.write(bundle / row["path"], row["path"])
        stream.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as stream:
        expected = {r["path"] for r in rows} | {"PAYLOAD_MANIFEST.json"}
        if stream.testzip() is not None or len(stream.namelist()) != len(expected) or set(stream.namelist()) != expected:
            raise ValueError("ZIP CRC or membership differs")
        for row in rows:
            if hashlib.sha256(stream.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("ZIP source hash differs")
        stream.extractall(args.output / "fresh_unpack")  # Verified locally assembled whitelist only.
    verify_assets(args.output / "fresh_unpack", allow_missing_external=True)
    result = subprocess.run([sys.executable, "-B", str(bundle / "code/server_gap_batch.py"),
        "--bundle-root", str(bundle), "--output", str(args.output / "plan_check")], capture_output=True, text=True)
    (args.output / "plan_check.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Local plan-only validation failed")
    plan_check = read(args.output / "plan_check/batch_receipt.json")
    if not plan_check["plan_validated"] or plan_check["model_runs_started"] != 0:
        raise ValueError("Plan-only check started work or did not validate")
    execute = ["python", "-u", "-B", "bundle/code/server_gap_batch.py", "--bundle-root", "bundle",
               "--output", "runs/public15_v001", "--execute"]
    receipt = dict(completed=True, archive=str(archive.resolve()), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), files=len(rows), reused_assets=inventory["external_assets"],
        payload_manifest_sha256=sha(bundle / "PAYLOAD_MANIFEST.json"), plan_sha256=sha(bundle / "data/full_runtime_plan.json"),
        server_base=SERVER_BASE, execute_command=execute, launcher_timeout_seconds=1800,
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in
                      (Path(__file__), EXP / "code/server_gap_batch.py", EXP / "code/gap_runtime_transport.py")},
        runtime_replay_receipt_sha256=sha(args.runtime_receipt), server_connections=0, model_calls=0,
        scoring_runs=0, local_plan_only_exit_code=result.returncode)
    save(args.output / "receipt.json", receipt)
    save(EXP / "analysis/packet_preparation_v001.json", receipt)
    save(args.output / "job.json", dict(server_base=SERVER_BASE,
        archive_local_path=archive.relative_to(ROOT).as_posix(), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive),
        verify_command=["python", "-B", "code/server_gap_batch.py", "--bundle-root", ".", "--output", "../deploy_plan_only"],
        execute_command=execute, status_paths=["runs/public15_v001/batch_receipt.json"], timeout_seconds=1800))
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
