"""Seal four public15 runtime arms after local preparation; reuse four weights."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261103_heads_runtime_and_3d"
BASE = PARENT / "versions/heads_runtime_v001"
VERSION = EXP / "versions/v001/participant"
PUBLIC = ROOT / "experiments/20261103_public15_baseline_prepare"
sys.path.append(str(PARENT / "code"))
from public_heads_batch import IDS, ENGINE_REL, ENGINE_SHA, MANIFEST_SHA, INDEX_SHA, RUNTIME_SHA, sha, exact, save
from server_full_runtime_batch import ARMS, FROZEN_PARENT, verify_assets

PREVIOUS = ROOT / "experiments/20261104_event_expert_fusion"
PARENT_PACKET = PREVIOUS / "runs/packet_v002/bundle"
PARENT_MANIFEST_SHA = "aa01e8489d85fea51e8e25435479b65faa6825573227dc7abeb24968229dd8a8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/packet_v001")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve existing packet output")
    exact(BASE / "parent_runtime_manifest.json", RUNTIME_SHA)
    parent = json.loads((BASE / "parent_runtime_manifest.json").read_text(encoding="utf-8"))
    files = {}
    for row in parent["files"]:
        source = BASE / "participant" / row["path"]
        exact(source, row["sha256"])
        files["version/participant/" + row["path"]] = source
    for source in sorted((VERSION / "pingpang/participant").rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or source.suffix == ".pyc":
            continue
        name = "version/participant/" + source.relative_to(VERSION).as_posix()
        if name in files and sha(files[name]) != sha(source):
            raise ValueError("New runtime modifies an unchanged official/P1 parent file: " + name)
        files[name] = source
    heads = VERSION / "pingpang/participant/weights/event_expert_final_v001"
    head_assets = {name: sha(heads / name) for name in ("spatial.pt", "spatial_normalization.json")}
    trajectory = VERSION / "pingpang/participant/weights/event_runtime_fast_v001"
    trajectory_head_assets = {name: sha(trajectory / name) for name in ("trajectory.pt", "trajectory_normalization.json")}
    fit = json.loads((EXP / "runs/full121_trajectory_v001/fit_result.json").read_text(encoding="utf-8"))
    if (fit["training_fits"] != 1 or fit["epochs"] != 80 or fit["evaluation_runs"] != 0 or
            fit["model_sha256"] != trajectory_head_assets["trajectory.pt"] or
            fit["normalization_sha256"] != trajectory_head_assets["trajectory_normalization.json"]):
        raise ValueError("Trajectory deployment weights differ from the single fixed fit")
    exact(PARENT_PACKET / "PAYLOAD_MANIFEST.json", PARENT_MANIFEST_SHA)
    old_inventory = json.loads((PARENT_PACKET / "PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    old_runtime = [row for row in old_inventory["files"] + old_inventory["external_assets"]
                   if row["path"].startswith("version/participant/")]
    if len(old_runtime) != 142:
        raise ValueError("Frozen parent runtime count differs")
    for row in old_runtime:
        exact(PARENT_PACKET / row["path"], row["sha256"])
    old_plan = json.loads((PARENT_PACKET / "data/full_runtime_plan.json").read_text(encoding="utf-8"))
    if head_assets != old_plan["head_assets"]:
        raise ValueError("SPATIAL_FAST must preserve original spatial event weights")
    exact(PUBLIC / "cache/public15/manifest.json", MANIFEST_SHA)
    exact(PUBLIC / "data/public15_native_index_v001.json", INDEX_SHA)
    index = json.loads((PUBLIC / "data/public15_native_index_v001.json").read_text(encoding="utf-8"))
    if [c["video_id"] for c in index["clips"]] != IDS:
        raise ValueError("Public15 identity mismatch")
    files["input/manifest.json"] = PUBLIC / "cache/public15/manifest.json"
    files["data/native_index.json"] = PUBLIC / "data/public15_native_index_v001.json"
    for clip in index["clips"]:
        source = PUBLIC / "cache/public15" / clip["path"]
        exact(source, clip["media_sha256"])
        files["input/" + clip["path"]] = source
    files["code/public_heads_batch.py"] = PARENT / "code/public_heads_batch.py"
    files["code/server_full_runtime_batch.py"] = EXP / "code/server_full_runtime_batch.py"
    files["rules/AGENTS.md"] = ROOT / "AGENTS.md"
    files["data/public_comparison_plan.json"] = EXP / "analysis/public_comparison_plan_v001.json"
    files["data/spatial_parent_manifest.json"] = PARENT_PACKET / "PAYLOAD_MANIFEST.json"
    files["data/runtime_cost_protocol.json"] = EXP / "protocol.json"
    comparison = json.loads(files["data/public_comparison_plan.json"].read_text(encoding="utf-8"))
    if comparison["current_arms"] != list(ARMS):
        raise ValueError("Comparison arms differ")
    for item in comparison["sources"].values():
        exact(ROOT / item["path"], item["sha256"])
    previous = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches"
    external_sources = {
        "version/participant/pingpang/participant/weights/ball.onnx": previous + "/public_v001/bundle/version/participant/pingpang/participant/weights/ball.onnx",
        "version/participant/basketball/participant/weights/player.onnx": previous + "/public_v001/bundle/version/participant/basketball/participant/weights/player.onnx",
        "version/participant/pingpang/participant/weights/public/table_keypoints_b2.pt": previous + "/reference_v001/bundle/version/participant/pingpang/participant/weights/public/table_keypoints_b2.pt",
        "version/participant/pingpang/participant/weights/public/uplifting_ours.pt": previous + "/reference_v001/bundle/version/participant/pingpang/participant/weights/public/uplifting_ours.pt"}
    engine_path = "/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache/" + ENGINE_REL
    plan = dict(schema="spatial_runtime_cost_public15.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS, arm_order=list(ARMS), decoder="gpu", runs_per_arm=1,
        video_ids=IDS, expected=dict(videos=15, frames=2109), head_assets=head_assets,
        trajectory_head_assets=trajectory_head_assets,
        frozen_parent=dict(server_bundle=FROZEN_PARENT, manifest_sha256=PARENT_MANIFEST_SHA,
            runtime_files=len(old_runtime), mode="Run original previous run.py and Solution in place; no current runtime imports"),
        engine=dict(server_path=engine_path, relative_cache_path=ENGINE_REL, sha256=ENGINE_SHA),
        per_arm_seconds=600, launcher_seconds=1800, estimated_open_minutes=[10, 20],
        estimate_basis="Four fixed runs; estimate based on previous measured complete spatial run and local component work, not a guarantee",
        model_runs=4, training_runs=0, GT_read=False, protected33_used=False,
        inputs="Exposed official public15 regression; no independent generalization claim",
        runtime="Original official runner in four arms; stable P1, frozen spatial parent, optimized spatial, complete2D trajectory",
        spatial_rgb="Parent unchanged; FAST bounded CPU RGB24 conversion without pixel audits; trajectory no spatial re-decode",
        timing=dict(primary="Official inference FPS/prepare/infer/total, plus complete child process wall",
            stages="Spatial decode-validation-cache, table, registration, lifting, event decisions per video",
            resources="Existing one-second process-tree RSS and GPU0 device-wide samples, not exact allocation peak",
            comparison="P1, frozen SPATIAL_PARENT, SPATIAL_FAST, TRAJECTORY once; actual output identity and cost, no assumed speedup"),
        failure="Stop first failed source/exit/integrity/format/coverage gate; retain output; no automatic retry",
        engine_policy="Reuse exact existing engine; log monitor rejects rebuild/decoder fallback; unchanged framework can begin work before termination",
        official_parent_manifest_sha256=RUNTIME_SHA, official_parent_files=len(parent["files"]),
        protocol_sha256=sha(EXP / "protocol.json"),
        comparison_plan_sha256=sha(EXP / "analysis/public_comparison_plan_v001.json"),
        trajectory_fit_receipt_sha256=sha(EXP / "runs/full121_trajectory_v001/fit_result.json"),
        spatial_fit_receipt_sha256=sha(PREVIOUS / "analysis/deployment_fit_v001.json"))
    args.output.mkdir(parents=True)
    bundle = args.output / "bundle"
    for name, source in files.items():
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle / "data/full_runtime_plan.json", plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    external = [dict(row, server_source=external_sources[row["path"]])
                for row in rows if row["path"] in external_sources]
    if len(external) != 4:
        raise ValueError("Expected precisely ball/player/table/lifting reusable assets")
    inventory = dict(schema="spatial_full_runtime_packet.v1",
        files=[row for row in rows if row["path"] not in external_sources], external_assets=external,
        GT_event_files=False, public_videos=15, protected33_used=False,
        external_assets_status="Exact historical server paths; existence and SHA checked when user opens server")
    save(bundle / "PAYLOAD_MANIFEST.json", inventory)
    verify_assets(bundle)
    archive = args.output / "full_runtime_public15_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as target:
        for row in rows:
            if row["path"] not in external_sources:
                target.write(bundle / row["path"], row["path"])
        target.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as source:
        if source.testzip() is not None:
            raise ValueError("ZIP CRC failure")
        expected_names = {row["path"] for row in rows} - set(external_sources)
        if set(source.namelist()) != expected_names | {"PAYLOAD_MANIFEST.json"}:
            raise ValueError("Archive inventory mismatch")
        import hashlib
        for row in rows:
            if row["path"] in external_sources:
                continue
            if hashlib.sha256(source.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("Archived member differs")
        fresh = args.output / "fresh_unpack"
        source.extractall(fresh)  # Names are the locally assembled, verified whitelist.
    verify_assets(fresh, allow_missing_external=True)
    verify_command = [sys.executable, "-B", str(bundle / "code/server_full_runtime_batch.py"),
                      "--bundle-root", str(bundle), "--output", str(args.output / "plan_check")]
    result = subprocess.run(verify_command, capture_output=True, text=True)
    (args.output / "plan_check.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Local plan-only execution failed")
    server_base = "/mnt/storage/experiments/20261104_spatial_runtime_cost/server_batches/public15_v001"
    execute = ["python", "-u", "-B", "bundle/code/server_full_runtime_batch.py", "--bundle-root", "bundle",
               "--output", "runs/public15_v001", "--execute"]
    save(args.output / "receipt.json", dict(completed=True, archive=str(archive.resolve()),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive), files=len(rows),
        reused_assets=external, payload_manifest_sha256=sha(bundle / "PAYLOAD_MANIFEST.json"),
        plan_sha256=sha(bundle / "data/full_runtime_plan.json"), server_base=server_base,
        execute_command=execute, launcher_timeout_seconds=1800,
        launch_policy="After user startup and server AGENTS/STATUS/task checks; detached process with PID, log, exit file",
        server_connections=0, model_calls=0, scoring_runs=0, local_plan_only_exit_code=result.returncode))
    save(args.output / "job.json", dict(server_base=server_base,
        archive_local_path=archive.relative_to(ROOT).as_posix(), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), verify_command=["python", "-B", "code/server_full_runtime_batch.py",
            "--bundle-root", ".", "--output", "../deploy_plan_only"],
        execute_command=execute, status_paths=["runs/public15_v001/batch_receipt.json"],
        timeout_seconds=1800))
    print(json.dumps(dict(archive=str(archive), archive_bytes=archive.stat().st_size,
                         files=len(rows), reused_assets=len(external))))


if __name__ == "__main__":
    main()
