"""Add one explicit table checkpoint to the existing complete MASKED public15 packet."""
import argparse
from copy import deepcopy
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
PRIOR = ROOT/"experiments/20261107_masked_gap_decision/runs/packet_v001/bundle"
PRIOR_MANIFEST_SHA = "9ab58a13aa053cba9cf68d16519397a00af45c2f161dd775483369c7575eb1b3"
PRIOR_PLAN_SHA = "e36ebe09c734d8fd8dfb8a35fc4f6d538a30db3ed7a07231361425444ab82e4a"
PACKAGE = EXP/"versions/v001/participant/pingpang/participant/table_guard_v001"
sys.path.insert(0, str(EXP/"code"))
import server_table_public_batch as batch
from public_heads_batch import exact, sha, save


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table-weights", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=EXP/"runs/public_packet_original_v001")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError("Preserve existing public packet output")
    exact(PRIOR/"PAYLOAD_MANIFEST.json", PRIOR_MANIFEST_SHA)
    exact(PRIOR/"data/full_runtime_plan.json", PRIOR_PLAN_SHA)
    inventory, plan = read(PRIOR/"PAYLOAD_MANIFEST.json"), deepcopy(read(PRIOR/"data/full_runtime_plan.json"))
    meta = read(args.metadata)
    exact(args.table_weights, meta["weights_sha256"])
    files = {}
    for row in inventory["files"]:
        source = PRIOR/row["path"]
        exact(source, row["sha256"])
        if source.stat().st_size != row["bytes"]:
            raise ValueError("Frozen parent file size differs")
        if row["path"] != "data/full_runtime_plan.json":
            files[row["path"]] = source
    prefix = "version/participant/pingpang/participant/"
    for source in sorted(PACKAGE.iterdir()):
        if source.is_file() and source.suffix != ".pyc":
            member = prefix+"table_guard_v001/"+source.name
            if member in files:
                raise ValueError("Table module collides with the frozen parent")
            files[member] = source
    weights_member, metadata_member = prefix+"weights/table_guard_v001/model_final.pth", prefix+"weights/table_guard_v001/metadata.json"
    files[weights_member], files[metadata_member] = args.table_weights, args.metadata
    files["code/server_table_public_batch.py"] = EXP/"code/server_table_public_batch.py"
    files["rules/AGENTS.md"] = ROOT/"AGENTS.md"
    prior_api = batch.module("table_public_packet_prior", PACKAGE/"prior.py")
    plan.update(schema="table_guard_public15_abba.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=batch.ARMS, arm_order=list(batch.ARMS), model_runs=4, runs_per_arm=1,
        head_assets={**plan["head_assets"], **{arm:plan["head_assets"]["DENSE_UNION"] for arm in batch.ARMS}},
        table_asset=dict(path=weights_member, sha256=sha(args.table_weights)),
        table_metadata_asset=dict(path=metadata_member, sha256=sha(args.metadata)), table_metadata=meta,
        table_prior_config=prior_api.Config().__dict__, spatial_models_loaded=True, lifting_model_loaded=False,
        table_model_loaded_per_arm={arm:arm.startswith("TABLE_") for arm in batch.ARMS},
        estimated_open_minutes=[8, 12],
        estimate_basis="Four existing public15 runs plus one batch3 table call per short video in the two B arms, preflight and transfer; estimate only",
        timing=dict(primary="Official inference FPS; prepare/infer/total and process wall separately",
            stages="Table sampling, RGB cache, one batch3, synchronized forward, post-gate and parent event decisions",
            resources="Unchanged one-second process-tree RSS and physical-GPU0 samples",
            comparison="Single MASKED_A/TABLE_A/TABLE_B/MASKED_B ABBA; report repeat and original-parent output identity"),
        inputs="Exposed official public15 runtime/coordinate regression; no development labels or protected data in payload",
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA,
        frozen_control_runtime_plan_sha256=PRIOR_PLAN_SHA,
        table_runtime_source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in PACKAGE.iterdir() if p.is_file()},
        table_interface_check_sha256=sha(EXP/"analysis/runtime_checks_v001.json"))
    args.output.mkdir(parents=True)
    bundle = args.output/"bundle"
    for name, source in files.items():
        target = bundle/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle/"data/full_runtime_plan.json", plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    save(bundle/"PAYLOAD_MANIFEST.json", dict(inventory, schema="table_public_runtime_packet.v1", files=rows,
        frozen_control_payload_manifest_sha256=PRIOR_MANIFEST_SHA))
    batch.verify_assets(bundle, allow_missing_external=True)
    archive = args.output/"table_public15_abba.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for row in rows:
            zipped.write(bundle/row["path"], row["path"])
        zipped.write(bundle/"PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as zipped:
        expected = {r["path"] for r in rows} | {"PAYLOAD_MANIFEST.json"}
        if zipped.testzip() is not None or len(zipped.namelist()) != len(expected) or set(zipped.namelist()) != expected:
            raise ValueError("ZIP CRC or membership differs")
        for row in rows:
            if hashlib.sha256(zipped.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("ZIP member hash differs")
    command = [sys.executable, "-B", str(bundle/"code/server_table_public_batch.py"),
               "--bundle-root", str(bundle), "--output", str(args.output/"plan_check")]
    result = subprocess.run(command, capture_output=True, text=True)
    (args.output/"plan_check.log").write_text(result.stdout+result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Local plan-only validation failed")
    check = read(args.output/"plan_check/batch_receipt.json")
    if not check["plan_validated"] or check["model_runs_started"] != 0:
        raise ValueError("Plan-only validation started work or did not validate")
    run_output = "runs/public15_abba_v001"
    server_base = "/mnt/storage/experiments/20261108_table_module_refinement/server_batches/"+args.output.name
    execute = ["python", "-u", "-B", "bundle/code/server_table_public_batch.py", "--bundle-root", "bundle",
               "--output", run_output, "--execute"]
    receipt = dict(completed=True, archive=str(archive), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), files=len(rows), external_assets=inventory["external_assets"],
        payload_manifest_sha256=sha(bundle/"PAYLOAD_MANIFEST.json"), plan_sha256=sha(bundle/"data/full_runtime_plan.json"),
        server_base=server_base, execute_command=execute, launcher_timeout_seconds=1800,
        table_weights_sha256=sha(args.table_weights), table_metadata_sha256=sha(args.metadata),
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__), EXP/"code/server_table_public_batch.py")},
        local_plan_only_exit_code=0, zip_crc_and_member_hashes_valid=True,
        server_connections=0, model_calls=0, training_runs=0, scoring_runs=0)
    save(args.output/"receipt.json", receipt)
    save(args.output/"job.json", dict(server_base=server_base,
        archive_local_path=archive.relative_to(ROOT).as_posix(), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), verify_command=["python", "-B", "code/server_table_public_batch.py",
            "--bundle-root", ".", "--output", "../deploy_plan_only"], execute_command=execute,
        status_paths=[run_output+"/batch_receipt.json"], timeout_seconds=1800))
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
