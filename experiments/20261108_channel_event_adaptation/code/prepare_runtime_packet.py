"""Seal the public15 ABBA job after paired-runtime and deployment checks finish."""
from copy import deepcopy
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PRIOR = ROOT / "experiments/20261107_masked_gap_decision/runs/packet_v001/bundle"
PRIOR_MANIFEST_SHA = "9ab58a13aa053cba9cf68d16519397a00af45c2f161dd775483369c7575eb1b3"
PRIOR_PLAN_SHA = "e36ebe09c734d8fd8dfb8a35fc4f6d538a30db3ed7a07231361425444ab82e4a"
PACKAGE = EXP / "versions/v001/participant/pingpang/participant/channel_adaptation_v001"
SERVER_BASE = "/mnt/storage/experiments/20261108_channel_event_adaptation/server_batches/public15_v001"
RUN_OUTPUT = "runs/public15_v001"
PACKAGE_FILES = {"__init__.py", "inputs.py", "runtime.py", "selector.py", "channel_detector.py", "solution.py"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact(path, expected):
    if sha(path) != expected:
        raise ValueError("File identity differs: " + str(path))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def checkpoint_assets(fit):
    """Check fixed deployment completion, checkpoint metadata and exact bytes."""
    import torch
    if (fit.get("completed") is not True or fit.get("training_fits") != 2
            or fit.get("public15_used") is not False or fit.get("protected33_used") is not False
            or set(fit.get("models", {})) != {"dense", "window"}):
        raise ValueError("Both fixed full121 deployment fits must complete first")
    assets, checks = {}, {}
    plan_path = EXP / "analysis/deployment_plan_v001.json"
    for kind, row in fit["models"].items():
        if row["epochs"] != 80 or row["seed"] != 20261103:
            raise ValueError("Deployment epoch or seed differs")
        for name in ("model", "normalization", "fit_result"):
            exact(ROOT / row[name]["path"], row[name]["sha256"])
        result = read(ROOT / row["fit_result"]["path"])
        if (result["training_videos"] != 121 or result["training_fits"] != 1
                or result["epochs"] != 80 or result["normalization_fits"] != 0
                or result["model_evaluation_runs"] != 0 or result["scoring_runs"] != 0
                or result["public15_used"] or result["protected33_used"]
                or result["model_sha256"] != row["model"]["sha256"]
                or result["normalization_sha256"] != row["normalization"]["sha256"]):
            raise ValueError("Deployment result or normalization provenance differs")
        exact(plan_path, result["plan_sha256"])
        checkpoint = torch.load(ROOT / row["model"]["path"], map_location="cpu", weights_only=True)
        if (tuple(checkpoint["classes"]) != ("table_contact", "racket_hit", "background")
                or checkpoint["epoch"] != 80 or checkpoint["seed"] != 20261103
                or checkpoint["training_videos"] != 121 or checkpoint["full_development_fit"] is not True
                or checkpoint["training_views"] != ["original", "augmented"]
                or "held_out_family" in checkpoint or not checkpoint["model_state_dict"]):
            raise ValueError("Checkpoint is not the fixed paired full121 fit")
        for field, filename in (("model", "model.pt"), ("normalization", "normalization.json")):
            assets[f"channel_adaptation_v001/{kind}/{filename}"] = (ROOT / row[field]["path"], row[field]["sha256"])
        checks[kind] = dict(epoch=80, seed=20261103, training_videos=121,
            architecture=checkpoint["architecture"], model_sha256=row["model"]["sha256"],
            normalization_sha256=row["normalization"]["sha256"])
    return assets, checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/packet_v001")
    parser.add_argument("--runtime-receipt", type=Path, default=EXP / "analysis/solution_runtime_replay_v001.json")
    parser.add_argument("--deployment-receipt", type=Path, default=EXP / "analysis/deployment_v001.json")
    parser.add_argument("--capture-receipt", type=Path, default=EXP / "analysis/live_channel_capture_checks_v001.json")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError("Preserve existing packet output")
    exact(PRIOR / "PAYLOAD_MANIFEST.json", PRIOR_MANIFEST_SHA)
    exact(PRIOR / "data/full_runtime_plan.json", PRIOR_PLAN_SHA)
    inventory, old_plan = read(PRIOR / "PAYLOAD_MANIFEST.json"), read(PRIOR / "data/full_runtime_plan.json")
    if inventory["GT_event_files"] or inventory["protected33_used"]:
        raise ValueError("Frozen control packet data boundary differs")
    replay, capture, fit = read(args.runtime_receipt), read(args.capture_receipt), read(args.deployment_receipt)
    if (replay.get("passed") is not True or replay.get("videos") != 121
            or replay.get("replaced_observations") != 531 or replay.get("total_candidates") != 17559
            or replay.get("solution_frame_xy_equals_frozen_lofo") is not True
            or replay.get("original_p1_capture_preserved") is not True
            or replay.get("video_lifecycle_cleared") is not True):
        raise ValueError("Complete native121 solution replay must pass first")
    if (capture.get("passed") is not True or capture.get("original_ch1_exact") is not True
            or capture.get("same_frame_fallback_exact") is not True
            or capture.get("nonuniform_pts_preserved") is not True
            or capture.get("no_extra_visual_forward") is not True
            or capture.get("reset_clears_records") is not True):
        raise ValueError("Live channel-capture contract checks must pass first")
    sources = sorted(PACKAGE.glob("*.py"))
    if {p.name for p in sources} != PACKAGE_FILES:
        raise ValueError("Expected the six frozen channel runtime source files")
    for p in sources:
        exact(p, replay["source_sha256"][p.relative_to(ROOT).as_posix()])
    assets, checkpoint_checks = checkpoint_assets(fit)
    files = {}
    for row in inventory["files"]:
        source = PRIOR / row["path"]
        exact(source, row["sha256"])
        if source.stat().st_size != row["bytes"]:
            raise ValueError("Frozen control payload size differs")
        if row["path"] != "data/full_runtime_plan.json":
            files[row["path"]] = source
    for source in sources:
        member = "version/participant/pingpang/participant/channel_adaptation_v001/" + source.name
        if member in files:
            raise ValueError("New package collides with frozen control")
        files[member] = source
    for name, (source, _) in assets.items():
        files["version/participant/pingpang/participant/weights/" + name] = source
    files["code/server_channel_batch.py"] = EXP / "code/server_channel_batch.py"
    files["data/channel_deployment_receipt.json"] = args.deployment_receipt
    # The full121 replay and training plan remain local; only their hashes are
    # recorded. No development observations, predictions, labels or GT are packed.
    spec = importlib.util.spec_from_file_location("channel_packet_batch", EXP / "code/server_channel_batch.py")
    batch = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(batch)
    plan = deepcopy(old_plan)
    base_heads = old_plan["head_assets"]["DENSE_UNION"]
    channel_heads = {name:digest for name, (_, digest) in assets.items()}
    heads = {"DENSE_UNION":base_heads, "MASKED_GAP":base_heads,
             **{arm:(base_heads if arm.startswith("MASKED_") else channel_heads) for arm in batch.ARMS}}
    plan.update(schema="channel_adaptation_public15_abba.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=batch.ARMS, arm_order=list(batch.ARMS), head_assets=heads, channel_head_assets=channel_heads,
        channel_contract=dict(original_p1_capture_preserved=True, original_window_support_preserved=True,
            gap_observation_basis="original", additional_visual_forwards=0, nominal_fps_used=False),
        model_runs=4, runs_per_arm=1, per_arm_seconds=600, launcher_seconds=1800,
        estimated_open_minutes=[10,15], estimate_basis="Four public15 ABBA runs, preflight, transfer and collection; estimate only.",
        timing=dict(primary="Official inference FPS, prepare/infer/total; process wall separately",
            stages="Channel selection, adapted event inference and original-gap decisions",
            resources="Existing process-tree RSS and GPU0 samples",
            comparison="Fixed MASKED_A/CHANNEL_A/CHANNEL_B/MASKED_B; compare both repeats and output identity"),
        inputs="Exposed public15 running/coordinate regression; no development cache or protected33 in payload",
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA,
        frozen_control_runtime_plan_sha256=PRIOR_PLAN_SHA,
        channel_deployment_receipt_sha256=sha(args.deployment_receipt),
        channel_runtime_replay_receipt_sha256=sha(args.runtime_receipt),
        channel_capture_receipt_sha256=sha(args.capture_receipt),
        channel_deployment_plan_sha256=sha(EXP / "analysis/deployment_plan_v001.json"),
        channel_checkpoint_checks=checkpoint_checks,
        channel_runtime_source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sources})
    args.output.mkdir(parents=True)
    bundle = args.output / "bundle"
    for name, source in files.items():
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle / "data/full_runtime_plan.json", plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    save(bundle / "PAYLOAD_MANIFEST.json", dict(inventory, schema="channel_adaptation_packet.v1", files=rows,
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA))
    batch.verify_assets(bundle, allow_missing_external=True)
    archive = args.output / "channel_public15_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for row in rows:
            zipped.write(bundle / row["path"], row["path"])
        zipped.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as zipped:
        expected = {row["path"] for row in rows} | {"PAYLOAD_MANIFEST.json"}
        if zipped.testzip() is not None or len(zipped.namelist()) != len(expected) or set(zipped.namelist()) != expected:
            raise ValueError("ZIP CRC or membership differs")
        for row in rows:
            if hashlib.sha256(zipped.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("ZIP member hash differs")
    command = [sys.executable, "-B", str(bundle / "code/server_channel_batch.py"),
               "--bundle-root", str(bundle), "--output", str(args.output / "plan_check")]
    result = subprocess.run(command, capture_output=True, text=True)
    (args.output / "plan_check.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Local plan-only validation failed")
    check = read(args.output / "plan_check/batch_receipt.json")
    if not check["plan_validated"] or check["model_runs_started"] != 0:
        raise ValueError("Plan-only check did not validate or started execution")
    execute = ["python", "-u", "-B", "bundle/code/server_channel_batch.py", "--bundle-root", "bundle",
               "--output", RUN_OUTPUT, "--execute"]
    receipt = dict(completed=True, archive=str(archive), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), files=len(rows), external_assets=inventory["external_assets"],
        payload_manifest_sha256=sha(bundle / "PAYLOAD_MANIFEST.json"), plan_sha256=sha(bundle / "data/full_runtime_plan.json"),
        server_base=SERVER_BASE, execute_command=execute, launcher_timeout_seconds=1800,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in
            (Path(__file__), EXP / "code/server_channel_batch.py", EXP / "code/channel_runtime_transport.py")},
        runtime_replay_receipt_sha256=sha(args.runtime_receipt), deployment_receipt_sha256=sha(args.deployment_receipt),
        checkpoint_checks=checkpoint_checks, server_connections=0, model_calls=0, scoring_runs=0,
        local_plan_only_exit_code=0)
    save(args.output / "receipt.json", receipt)
    save(EXP / "analysis/public15_runtime_plan_v001.json", plan)
    save(EXP / "analysis" / ("packet_preparation_" + args.output.name.removeprefix("packet_") + ".json"), receipt)
    save(args.output / "job.json", dict(server_base=SERVER_BASE,
        archive_local_path=archive.relative_to(ROOT).as_posix(), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), verify_command=["python", "-B", "code/server_channel_batch.py",
            "--bundle-root", ".", "--output", "../deploy_plan_only"], execute_command=execute,
        status_paths=[RUN_OUTPUT + "/batch_receipt.json"], timeout_seconds=1800))
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
