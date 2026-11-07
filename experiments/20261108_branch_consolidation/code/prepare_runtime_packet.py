"""Join the two sealed runtime packets without changing inference code or weights."""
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
TABLE = ROOT/"experiments/20261108_table_module_refinement/runs/public_packet_original_v001/bundle"
CHANNEL = ROOT/"experiments/20261108_channel_event_adaptation/runs/packet_v001/bundle"
TABLE_MANIFEST = "7f1fba3e0ac4c47678daddb715e128d4b03482ec9354bd5ffe7331c6d19a5dbc"
CHANNEL_MANIFEST = "d89803863d25fd511bfdd9c9db413cff6147ff2b32ce519a13df0f46ca70bc4a"
SERVER_BASE = "/mnt/storage/experiments/20261108_branch_consolidation/server_batches/public15_v001"
import server_branch_batch as batch
read, exact, sha, save, require = batch.read, batch.exact, batch.sha, batch.save, batch.require


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP/"runs/packet_v001")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.output.exists():
        raise FileExistsError("Preserve existing runtime packet")
    exact(TABLE/"PAYLOAD_MANIFEST.json", TABLE_MANIFEST)
    exact(CHANNEL/"PAYLOAD_MANIFEST.json", CHANNEL_MANIFEST)
    inventory, channel_inventory = read(TABLE/"PAYLOAD_MANIFEST.json"), read(CHANNEL/"PAYLOAD_MANIFEST.json")
    plan, cp = deepcopy(read(TABLE/"data/full_runtime_plan.json")), read(CHANNEL/"data/full_runtime_plan.json")
    require(inventory["external_assets"] == channel_inventory["external_assets"]
        and plan["masked_gap_asset"] == cp["masked_gap_asset"]
        and plan["head_assets"]["DENSE_UNION"] == cp["head_assets"]["DENSE_UNION"], "Shared frozen parent assets differ")
    files, source_hashes = {}, {}
    for row in inventory["files"]:
        source = TABLE/row["path"]
        exact(source, row["sha256"])
        require(source.stat().st_size == row["bytes"], "Table packet size differs")
        if row["path"] != "data/full_runtime_plan.json":
            files[row["path"]] = source
            source_hashes[row["path"]] = row["sha256"]
    prefixes = ("version/participant/pingpang/participant/channel_adaptation_v001/",
                "version/participant/pingpang/participant/weights/channel_adaptation_v001/")
    added = []
    for row in channel_inventory["files"]:
        name, source = row["path"], CHANNEL/row["path"]
        if name in files and name.startswith("version/participant/"):
            require(row["sha256"] == source_hashes[name], "Shared inference source or model differs: "+name)
        if name.startswith(prefixes) or name == "code/server_channel_batch.py":
            exact(source, row["sha256"])
            require(source.stat().st_size == row["bytes"] and name not in files, "Channel addition collides")
            files[name] = source
            added.append(name)
    require(len(added) == 11, "Expected six channel sources, four head assets and one existing validator")
    files["code/server_branch_batch.py"] = EXP/"code/server_branch_batch.py"
    files["rules/AGENTS.md"] = ROOT/"AGENTS.md"
    plan.update(schema="branch_consolidation_public15_abba.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=batch.ARMS, arm_order=list(batch.ARMS), channel_head_assets=cp["channel_head_assets"],
        channel_contract=cp["channel_contract"],
        head_assets={**plan["head_assets"], **{arm:(cp["channel_head_assets"] if arm.startswith("CHANNEL_")
            else plan["head_assets"]["DENSE_UNION"]) for arm in batch.ARMS}},
        table_model_loaded_per_arm={arm:True for arm in batch.ARMS},
        frozen_table_payload_manifest_sha256=TABLE_MANIFEST, frozen_channel_payload_manifest_sha256=CHANNEL_MANIFEST,
        channel_checkpoint_checks=cp["channel_checkpoint_checks"],
        runtime_inference_sources_changed=False, channel_added_members=added,
        estimated_open_minutes=[8,12], estimate_basis="Four existing complete public15 chains plus checks/transfer; estimate only",
        timing=dict(primary="Official infer FPS; prepare/infer/total and process wall separately",
            stages="Same shared-RGB table costs on both complete parents", resources="Existing RSS/GPU0 one-second sampling",
            comparison="MASKED_TABLE_A/CHANNEL_TABLE_A/CHANNEL_TABLE_B/MASKED_TABLE_B, one ABBA"))
    args.output.mkdir(parents=True)
    bundle = args.output/"bundle"
    for name, source in files.items():
        target = bundle/name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    save(bundle/"data/full_runtime_plan.json", plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    save(bundle/"PAYLOAD_MANIFEST.json", dict(inventory, schema="branch_consolidation_packet.v1", files=rows))
    batch.verify_assets(bundle, allow_missing_external=True)
    archive = args.output/"channel_table_public15_abba.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for row in rows:
            zipped.write(bundle/row["path"], row["path"])
        zipped.write(bundle/"PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as zipped:
        wanted = {r["path"] for r in rows} | {"PAYLOAD_MANIFEST.json"}
        require(zipped.testzip() is None and len(zipped.namelist()) == len(wanted) and set(zipped.namelist()) == wanted,
                "ZIP CRC or members differ")
        for row in rows:
            require(hashlib.sha256(zipped.read(row["path"])).hexdigest() == row["sha256"], "ZIP member hash differs")
    checked = subprocess.run([sys.executable,"-B",str(bundle/"code/server_branch_batch.py"),"--bundle-root",str(bundle),
        "--output",str(args.output/"plan_check")],capture_output=True,text=True)
    (args.output/"plan_check.log").write_text(checked.stdout+checked.stderr,encoding="utf-8")
    require(checked.returncode == 0, "Plan-only check failed")
    result = read(args.output/"plan_check/batch_receipt.json")
    require(result["plan_validated"] and result["model_runs_started"] == 0, "Plan-only check started a model")
    execute = ["python","-u","-B","bundle/code/server_branch_batch.py","--bundle-root","bundle",
               "--output","runs/public15_v001","--execute"]
    receipt = dict(completed=True, archive=str(archive), archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
        files=len(rows), payload_manifest_sha256=sha(bundle/"PAYLOAD_MANIFEST.json"),
        plan_sha256=sha(bundle/"data/full_runtime_plan.json"), table_weights_sha256=batch.TABLE_SHA,
        channel_head_assets=cp["channel_head_assets"], table_entrypoints=batch.ARMS,
        server_base=SERVER_BASE, execute_command=execute, launcher_timeout_seconds=1800,
        unchanged_runtime_sources=True, additions=added, local_plan_only_exit_code=0,
        zip_crc_and_member_hashes_valid=True, model_calls=0, training_runs=0, scoring_runs=0, server_connections=0,
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),EXP/"code/server_branch_batch.py")})
    save(args.output/"receipt.json",receipt)
    save(args.output/"job.json",dict(server_base=SERVER_BASE, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size,archive_sha256=sha(archive),
        verify_command=["python","-B","code/server_branch_batch.py","--bundle-root",".","--output","../deploy_plan_only"],
        execute_command=execute,status_paths=["runs/public15_v001/batch_receipt.json"],timeout_seconds=1800))
    print(json.dumps(receipt,ensure_ascii=False))


if __name__ == "__main__":
    main()
