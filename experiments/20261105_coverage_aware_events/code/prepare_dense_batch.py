"""Package unchanged window/old-union controls and the frozen dense union."""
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
PARENT = ROOT / "experiments/20261103_heads_runtime_and_3d"
BASE = PARENT / "versions/heads_runtime_v001"
VERSION = EXP / "versions/v001/participant"
PUBLIC = ROOT / "experiments/20261103_public15_baseline_prepare"
OLD = ROOT / "experiments/20261104_spatial_runtime_cost"
WINDOW_PARENT = ROOT / "experiments/20261105_union_event_decision"
PRIOR = ROOT / "experiments/20261105_joint_event_context/runs/packet_v001/bundle"
sys.path.append(str(PARENT / "code"))
from public_heads_batch import IDS, ENGINE_REL, ENGINE_SHA, MANIFEST_SHA, INDEX_SHA, RUNTIME_SHA, sha, exact, save
from server_dense_batch import ARMS, verify_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/packet_v001")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Preserve previous packet")
    exact(BASE / "parent_runtime_manifest.json", RUNTIME_SHA)
    parent = json.loads((BASE / "parent_runtime_manifest.json").read_text(encoding="utf-8"))
    files = {}
    for row in parent["files"]:
        source = BASE / "participant" / row["path"]
        exact(source, row["sha256"])
        files["version/participant/" + row["path"]] = source
    # Reuse the preceding accepted packet's entire source snapshot. Only the
    # new dense package is added; the two old arms cannot inherit source edits.
    prior_inventory = json.loads((PRIOR / "PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    prior_plan = json.loads((PRIOR / "data/full_runtime_plan.json").read_text(encoding="utf-8"))
    if prior_plan["engine"]["sha256"] != ENGINE_SHA:
        raise ValueError("Previously measured detector engine differs")
    for row in prior_inventory["files"]:
        name = row["path"]
        if not name.startswith("version/participant/") or "/weights/" in name:
            continue
        source = PRIOR / name
        exact(source, row["sha256"])
        local = VERSION / name.removeprefix("version/participant/")
        if local.exists():
            exact(local, row["sha256"])
        if name in files and sha(files[name]) != row["sha256"]:
            raise ValueError("Original official/P1 parent changed: " + name)
        files[name] = source
    for source in sorted((VERSION / "pingpang/participant/dense_context_v001").rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or source.suffix == ".pyc":
            continue
        name = "version/participant/" + source.relative_to(VERSION).as_posix()
        if name in files and sha(files[name]) != sha(source):
            raise ValueError("Dense package collides with a frozen control source: " + name)
        files[name] = source
    old_weights = OLD / "versions/v001/participant/pingpang/participant/weights/event_runtime_fast_v001"
    window_weights = WINDOW_PARENT / "weights/event_window_v001"
    dense_weights = EXP / "weights/dense_context_v001"
    assets = {}
    for arm, directory, names, destination in (
        ("TRAJECTORY", old_weights, ("trajectory.pt", "trajectory_normalization.json"), "event_runtime_fast_v001"),
        ("WINDOW", window_weights, ("model.pt", "normalization.json"), "event_window_v001"),
        ("DENSE", dense_weights, ("model.pt", "normalization.json"), "dense_context_v001")):
        assets[arm] = {name: sha(directory / name) for name in names}
        for name in names:
            files["version/participant/pingpang/participant/weights/" + destination + "/" + name] = directory / name
    head_assets = dict(WINDOW=assets["WINDOW"], OLD_UNION=dict(assets["TRAJECTORY"], **assets["WINDOW"]),
        DENSE_UNION={**{"dense_context_v001/"+name:digest for name,digest in assets["DENSE"].items()},
            **{"event_window_v001/"+name:digest for name,digest in assets["WINDOW"].items()}})
    if head_assets["WINDOW"] != prior_plan["head_assets"]["WINDOW"] or head_assets["OLD_UNION"] != prior_plan["head_assets"]["UNION"]:
        raise ValueError("Previously measured control weights changed")
    old_fit = json.loads((OLD / "runs/full121_trajectory_v001/fit_result.json").read_text(encoding="utf-8"))
    if (old_fit["model_sha256"] != assets["TRAJECTORY"]["trajectory.pt"]
            or old_fit["normalization_sha256"] != assets["TRAJECTORY"]["trajectory_normalization.json"]):
        raise ValueError("Old deployment weights changed")
    fit_paths = dict(WINDOW=WINDOW_PARENT / "analysis/deployment_fit_v001.json",
                     DENSE=EXP / "analysis/deployment_fit_v001.json")
    for arm, path in fit_paths.items():
        fit = json.loads(path.read_text(encoding="utf-8"))
        if (fit["model_sha256"] != assets[arm]["model.pt"]
                or fit["normalization_sha256"] != assets[arm]["normalization.json"]
                or fit["training_fits"] != 1 or fit["epochs"] != 80 or fit["model_evaluation_runs"] != 0):
            raise ValueError("Deployment weights differ from fixed fit: " + arm)
    replay_path = EXP / "analysis/runtime_replay_v001.json"
    replay = json.loads(replay_path.read_text(encoding="utf-8"))
    if (not replay["passed"] or replay["processed_videos"] != 121
            or replay["candidate_rows"] != 17028 or replay["window_rows"] != 17028
            or not replay["all_candidate_dicts_exact"] or not replay["all_windows_exact"]
            or not replay["all_candidates_scored"]
            or not all(replay["selected_frame_pts_xy_exact"].values())):
        raise ValueError("Dense runtime semantic replay incomplete")
    combined_path = EXP / "analysis/combined_runtime_v002.json"
    combined = json.loads(combined_path.read_text(encoding="utf-8"))
    if (not combined["passed"] or combined["processed_videos"] != 121
            or not all(combined["selected_frame_pts_xy_exact"].values())
            or not combined["all_parent_candidate_dicts_exact"] or not combined["all_parent_contexts_exact"]
            or not combined["all_parent_row_mappings_exact"]):
        raise ValueError("Combined sparse-window/dense runtime acceptance incomplete")
    compatibility_path = EXP / "analysis/deployment_runtime_compatibility_v001.json"
    compatibility = json.loads(compatibility_path.read_text(encoding="utf-8"))
    if not compatibility["passed"]:
        raise ValueError("Actual deployment runtime compatibility incomplete")
    for arm, directory in (("DENSE", dense_weights), ("WINDOW", window_weights)):
        for name, digest in assets[arm].items():
            if compatibility["assets"][(directory / name).relative_to(ROOT).as_posix()] != digest:
                raise ValueError("Compatibility check used different deployment weights")
    exact(PUBLIC / "cache/public15/manifest.json", MANIFEST_SHA)
    exact(PUBLIC / "data/public15_native_index_v001.json", INDEX_SHA)
    index = json.loads((PUBLIC / "data/public15_native_index_v001.json").read_text(encoding="utf-8"))
    if [c["video_id"] for c in index["clips"]] != IDS:
        raise ValueError("Wrong public input")
    files["input/manifest.json"] = PUBLIC / "cache/public15/manifest.json"
    files["data/native_index.json"] = PUBLIC / "data/public15_native_index_v001.json"
    for clip in index["clips"]:
        source = PUBLIC / "cache/public15" / clip["path"]
        exact(source, clip["media_sha256"])
        files["input/" + clip["path"]] = source
    files.update({"code/public_heads_batch.py": PARENT / "code/public_heads_batch.py",
        "code/server_dense_batch.py": EXP / "code/server_dense_batch.py",
        "rules/AGENTS.md": ROOT / "AGENTS.md", "data/research_protocol.json": EXP / "protocol_v001.json",
        "data/public_comparison_plan.json": EXP / "analysis/public_comparison_plan_v001.json",
        "data/window_fit_receipt.json": fit_paths["WINDOW"], "data/dense_fit_receipt.json": fit_paths["DENSE"],
        "data/combined_runtime.json": combined_path,
        "data/combined_runtime_initial_report.json": EXP / "analysis/combined_runtime_v001.json",
        "data/runtime_replay.json": replay_path, "data/deployment_runtime_compatibility.json": compatibility_path,
        "data/deployment_protocol.json": EXP / "deployment_protocol_v001.json"})
    comparison = json.loads(files["data/public_comparison_plan.json"].read_text(encoding="utf-8"))
    if comparison["current_arms"] != list(ARMS):
        raise ValueError("Public comparison arms differ")
    deployment = json.loads(files["data/deployment_protocol.json"].read_text(encoding="utf-8"))
    if {arm["name"]:arm["module"] for arm in deployment["public_arms"]} != ARMS:
        raise ValueError("Frozen deployment arms differ")
    inherited = comparison["inherited_comparison_plan"]
    exact(ROOT / inherited["path"], inherited["sha256"])
    # GT paths/hashes are inherited metadata, not read in package preparation.
    # The unchanged post-run scorer checks them before any public score call.
    previous = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/public_v001/bundle/"
    external_sources = {name: previous + name for name in (
        "version/participant/pingpang/participant/weights/ball.onnx",
        "version/participant/basketball/participant/weights/player.onnx")}
    engine_path = "/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/run_native121/S1/trt_cache/" + ENGINE_REL
    plan = dict(schema="dense_union_public15.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS, arm_order=list(ARMS), decoder="gpu", runs_per_arm=1, video_ids=IDS,
        expected=dict(videos=15, frames=2109), head_assets=head_assets,
        engine=dict(server_path=engine_path, relative_cache_path=ENGINE_REL, sha256=ENGINE_SHA),
        per_arm_seconds=600, launcher_seconds=1800, estimated_open_minutes=[10, 15],
        estimate_basis="Three short public15 runs plus preflight/transfer/collection; dense union realvideo cost unmeasured;10-15minutes is an estimate, not a guarantee",
        model_runs=3, training_runs=0, GT_read=False, protected33_used=False,
        spatial_models_loaded=False, inputs="Exposed public15 regression, not independent evaluation",
        timing=dict(primary="Official inference FPS and prepare/infer/total; child process wall separately",
            stages="Shared candidate/features and CPU decisions in per-video receipts",
            resources="Existing process-tree RSS and GPU0 device-wide samples",
            comparison="Single fixed order, no repeatability or cachedFPS claim"),
        failure="Stop failed source/exit/integrity/coverage; preserve evidence; no automatic retry",
        official_parent_manifest_sha256=RUNTIME_SHA, official_parent_files=len(parent["files"]),
        protocol_sha256=sha(EXP / "protocol_v001.json"), comparison_plan_sha256=sha(files["data/public_comparison_plan.json"]),
        old_fit_receipt_sha256=sha(OLD / "runs/full121_trajectory_v001/fit_result.json"),
        fit_receipt_sha256={arm:sha(path) for arm,path in fit_paths.items()},
        frozen_control_payload_manifest_sha256=sha(PRIOR / "PAYLOAD_MANIFEST.json"),
        frozen_control_runtime_plan_sha256=sha(PRIOR / "data/full_runtime_plan.json"),
        dense_replay_numerical_gate_passed=replay["passed"],
        dense_replay_maximum_probability_difference=replay["maximum_probability_difference"],
        combined_runtime_receipt_sha256=sha(combined_path))
    args.output.mkdir(parents=True)
    bundle = args.output / "bundle"
    for name, source in files.items():
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle / "data/full_runtime_plan.json", plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    external = [dict(row, server_source=external_sources[row["path"]]) for row in rows if row["path"] in external_sources]
    if len(external) != 2:
        raise ValueError("Expected official ball/player assets only")
    inventory = dict(schema="dense_union_packet.v1", files=[r for r in rows if r["path"] not in external_sources],
        external_assets=external, GT_event_files=False, public_videos=15, protected33_used=False)
    save(bundle / "PAYLOAD_MANIFEST.json", inventory)
    verify_assets(bundle)
    archive = args.output / "dense_public15_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as target:
        for row in inventory["files"]:
            target.write(bundle / row["path"], row["path"])
        target.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as source:
        if source.testzip() is not None or set(source.namelist()) != {r["path"] for r in inventory["files"]} | {"PAYLOAD_MANIFEST.json"}:
            raise ValueError("ZIP CRC or member mismatch")
        for row in inventory["files"]:
            if hashlib.sha256(source.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("Archived member differs")
        fresh = args.output / "fresh_unpack"
        source.extractall(fresh)  # Locally assembled and verified whitelist only.
    verify_assets(fresh, allow_missing_external=True)
    result = subprocess.run([sys.executable, "-B", str(bundle / "code/server_dense_batch.py"),
        "--bundle-root", str(bundle), "--output", str(args.output / "plan_check")], capture_output=True, text=True)
    (args.output / "plan_check.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Local plan validation failed")
    server_base = "/mnt/storage/experiments/20261105_coverage_aware_events/server_batches/public15_v001"
    execute = ["python", "-u", "-B", "bundle/code/server_dense_batch.py", "--bundle-root", "bundle", "--output", "runs/public15_v001", "--execute"]
    receipt = dict(completed=True, archive=str(archive.resolve()), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), files=len(rows), reused_assets=external,
        payload_manifest_sha256=sha(bundle / "PAYLOAD_MANIFEST.json"), plan_sha256=sha(bundle / "data/full_runtime_plan.json"),
        server_base=server_base, execute_command=execute, launcher_timeout_seconds=1800,
        server_connections=0, model_calls=0, scoring_runs=0, local_plan_only_exit_code=result.returncode)
    save(args.output / "receipt.json", receipt)
    save(EXP / "analysis/packet_preparation_v001.json", receipt)
    save(args.output / "job.json", dict(server_base=server_base, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
        verify_command=["python", "-B", "code/server_dense_batch.py", "--bundle-root", ".", "--output", "../deploy_plan_only"],
        execute_command=execute, status_paths=["runs/public15_v001/batch_receipt.json"], timeout_seconds=1800))
    print(json.dumps(dict(completed=True, archive_bytes=archive.stat().st_size, files=len(rows), external_assets=len(external))))


if __name__ == "__main__":
    main()
