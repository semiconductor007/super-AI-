"""Seal the frozen candidate and two allowed input scopes; hashes/plan only."""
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
VERSION = EXP / "versions/v001/participant"
PRIOR = ROOT / "experiments/20261105_coverage_aware_events/runs/packet_v001/bundle"
FIXED = ROOT / "experiments/20261105_current_frame_table/runs/packet_v003/bundle"
HELPERS = ROOT / "experiments/20261103_heads_runtime_and_3d/code"
PRIOR_SHA = "af9a6a0d474d7352409c50a13901575fb38248a254571fb5c01a59b0bcb573bb"
FIXED_SHA = "8d6d09d5af453eba38a8415eeaa4af7d6f9a05cd63fb7c5064e817d83b5e8e1c"
HELPER_SHA = "237e1eceb1112f33724615afef39ebebcfc5d6942de255b21502ba5552a805d6"
SERVER_BASE = "/mnt/storage/experiments/20261106_streaming_3d_restore/server_batches/dual_scope_v001"
PUBLIC_SERVER = "/mnt/storage/experiments/20261105_coverage_aware_events/server_batches/public15_v001/bundle/"
FIXED_SERVER = "/mnt/storage/experiments/20261105_current_frame_table/server_batches/probe10_v001/bundle/"
REFERENCE_SERVER = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/reference_v001/bundle/"
sys.path.append(str(HELPERS))
from public_heads_batch import ENGINE_REL, ENGINE_SHA, sha, exact, save
from server_batch import ARMS, SCOPES, TABLE_SHA, LIFTING_SHA, verify_assets, validate_protocol


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/packet_v001")
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to((EXP / "runs").resolve()):
        raise ValueError("Packet output must remain inside this experiment's runs directory")
    if args.output.exists():
        raise FileExistsError("Preserve previous packet; choose a new output")
    protocol_path = EXP / "protocol_v001.json"
    check_path = EXP / "analysis/local_checks_v001.json"
    protocol, check = read(protocol_path), read(check_path)
    validate_protocol(protocol)
    if not check["passed"]:
        raise ValueError("Local checks not passed; candidate cannot be sealed")
    exact(PRIOR / "PAYLOAD_MANIFEST.json", PRIOR_SHA)
    exact(FIXED / "PAYLOAD_MANIFEST.json", FIXED_SHA)
    exact(HELPERS / "public_heads_batch.py", HELPER_SHA)
    prior, previous = read(PRIOR / "PAYLOAD_MANIFEST.json"), read(PRIOR / "data/full_runtime_plan.json")
    fixed = read(FIXED / "PAYLOAD_MANIFEST.json")
    prior_rows = {r["path"]: r for r in prior["files"] + prior["external_assets"]}
    exact(PRIOR / "data/full_runtime_plan.json", prior_rows["data/full_runtime_plan.json"]["sha256"])
    fixed_rows = {r["path"]: r for r in fixed["files"] + fixed["external_assets"]}
    files, external = {}, []
    # Preserve the measured 2D source and all official framework files exactly.
    for name, row in prior_rows.items():
        if name.startswith("version/participant/") and "/weights/" not in name:
            source = PRIOR / name
            exact(source, row["sha256"])
            files[name] = source
    for source in sorted(VERSION.rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or "weights" in source.parts or source.suffix == ".pyc":
            continue
        name = "version/participant/" + source.relative_to(VERSION).as_posix()
        if name in files and sha(source) != sha(files[name]):
            raise ValueError("Frozen control/framework changed: " + name)
        files[name] = source
    candidate_prefix = "version/participant/pingpang/participant/streaming_3d_v001/"
    candidate_sources = {name: sha(source) for name, source in files.items() if name.startswith(candidate_prefix)}
    if candidate_prefix + "solution.py" not in candidate_sources:
        raise ValueError("New candidate entrypoint missing")
    expected_sources = {name.removeprefix(candidate_prefix): digest for name, digest in candidate_sources.items()}
    if check["candidate_source_sha256"] != expected_sources:
        raise ValueError("Local checks did not verify the final candidate source identity")
    head_assets = previous["head_assets"]["DENSE_UNION"]
    for name, digest in head_assets.items():
        relative = "version/participant/pingpang/participant/weights/" + name
        source = PRIOR / relative
        exact(source, digest)
        exact(VERSION / "pingpang/participant/weights" / name, digest)
        files[relative] = source

    def reuse(name, source, digest, server_source):
        exact(source, digest)
        external.append(dict(path=name, bytes=source.stat().st_size, sha256=digest,
            server_source=server_source, local_identity_source=source.relative_to(ROOT).as_posix(),
            current_server_exists_verified=False))

    for name in ("version/participant/pingpang/participant/weights/ball.onnx",
                 "version/participant/basketball/participant/weights/player.onnx"):
        row = prior_rows[name]
        reuse(name, PRIOR / name, row["sha256"], row["server_source"])
    public_model_root = ROOT / "experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant/weights/z_auto"
    for filename, digest in (("table_keypoints_b2.pt", TABLE_SHA), ("uplifting_ours.pt", LIFTING_SHA)):
        name = "version/participant/pingpang/participant/weights/public/" + filename
        reuse(name, public_model_root / filename, digest, REFERENCE_SERVER + name)
    # Native metadata and existing uploaded media are reused, never redecoded.
    for scope, source_bundle, rows, server in (
            ("public15", PRIOR, prior_rows, PUBLIC_SERVER),
            ("fixed10_cpu", FIXED, fixed_rows, FIXED_SERVER)):
        files["inputs/" + scope + "/manifest.json"] = source_bundle / "input/manifest.json"
        files["data/" + scope + "_native_index.json"] = source_bundle / "data/native_index.json"
        for source_name in ("input/manifest.json", "data/native_index.json"):
            exact(source_bundle / source_name, rows[source_name]["sha256"])
        index = read(source_bundle / "data/native_index.json")
        if [r["video_id"] for r in index["clips"]] != SCOPES[scope]["video_ids"]:
            raise ValueError("Fixed media selection differs")
        for clip in index["clips"]:
            old_name = "input/" + clip["path"]
            new_name = "inputs/" + scope + "/" + clip["path"]
            if rows[old_name]["sha256"] != clip["media_sha256"]:
                raise ValueError("Previous media index differs")
            reuse(new_name, source_bundle / old_name, clip["media_sha256"], server + old_name)
    files.update({"code/public_heads_batch.py": HELPERS / "public_heads_batch.py",
        "code/server_batch.py": EXP / "code/server_batch.py", "rules/AGENTS.md": ROOT / "AGENTS.md",
        "data/protocol.json": protocol_path, "data/local_checks.json": check_path,
        "data/development_videos.json": ROOT / "experiments/20261102_research_foundation/data/development_videos.json"})
    args.output.mkdir(parents=True)
    bundle = args.output / "bundle"
    for name, source in files.items():
        target = bundle / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    plan = dict(schema="streaming_3d_dual_scope.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        arms=ARMS, arm_order=list(ARMS), scopes=SCOPES, scope_order=list(SCOPES),
        runs_per_arm_per_scope=1, head_assets=head_assets, public_assets=dict(table=TABLE_SHA, lifting=LIFTING_SHA),
        engine=previous["engine"], per_arm_seconds=600, launcher_seconds=1800,
        estimated_open_minutes=[15, 20],
        estimate_basis="Four short runs plus preflight, asset verification, transfer and collection; new full-chain cost unmeasured, estimate not guarantee",
        model_runs=4, training_runs=0, scoring_runs=0, GT_read=False, protected33_used=False,
        protocol_sha256=sha(protocol_path), local_checks_sha256=sha(check_path), candidate_source_sha256=candidate_sources,
        frozen_control_payload_manifest_sha256=PRIOR_SHA, fixed10_payload_manifest_sha256=FIXED_SHA,
        media_reused_remotely=True, automatic_scope_expansion=False,
        decoder_note="Public15 GPU and fixed10 official CPU are separate cost scopes; no retry of native10 GPU decoding and no official core edits",
        timing=dict(primary="Official inference FPS and prepare/infer/total; child process wall separately for each scope",
            stages="Per-video streaming/table/registration/lifting/window/decision receipts and complete evidence",
            resources="Same 2/1/1 parent prelude; process-tree RSS/GPU0 device-wide samples, per-module thread settings recorded separately",
            comparison="Single fixed-order pair per scope; no cross-decoder FPS subtraction or repeatability claim"),
        failure="Stop failed source/exit/integrity/output coverage; preserve evidence; no automatic retry")
    if plan["engine"]["sha256"] != ENGINE_SHA or plan["engine"]["relative_cache_path"] != ENGINE_REL:
        raise ValueError("Measured detector engine differs")
    save(bundle / "data/full_runtime_plan.json", plan)
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p))
            for p in sorted(bundle.rglob("*")) if p.is_file()]
    save(bundle / "PAYLOAD_MANIFEST.json", dict(schema="streaming_3d_packet.v1", files=rows,
        external_assets=external, labels_included=False, public_videos=15, development_videos=10,
        protected33_used=False, parent_source_snapshot="coverage_aware_events packet_v001"))
    verify_assets(bundle, allow_missing_external=True)
    archive = args.output / "streaming_3d_dual_scope_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as target:
        for row in rows:
            target.write(bundle / row["path"], row["path"])
        target.write(bundle / "PAYLOAD_MANIFEST.json", "PAYLOAD_MANIFEST.json")
    with zipfile.ZipFile(archive) as stream:
        if stream.testzip() is not None or set(stream.namelist()) != {r["path"] for r in rows} | {"PAYLOAD_MANIFEST.json"}:
            raise ValueError("ZIP CRC or inventory mismatch")
        for row in rows:
            if hashlib.sha256(stream.read(row["path"])).hexdigest() != row["sha256"]:
                raise ValueError("Archived member differs")
    result = subprocess.run([sys.executable, "-B", str(bundle / "code/server_batch.py"), "--bundle-root", str(bundle),
        "--output", str(args.output / "plan_only")], capture_output=True, text=True, encoding="utf-8")
    (args.output / "plan_only.log").write_text(result.stdout + result.stderr, encoding="utf-8")
    if result.returncode:
        raise RuntimeError("Local plan-only failed; preserve outputs")
    execute = ["python", "-u", "-B", "bundle/code/server_batch.py", "--bundle-root", "bundle",
               "--output", "runs/dual_scope_v001", "--execute"]
    receipt = dict(completed=True, archive=str(archive.resolve()), archive_bytes=archive.stat().st_size,
        archive_sha256=sha(archive), payload_manifest_sha256=sha(bundle / "PAYLOAD_MANIFEST.json"),
        plan_sha256=sha(bundle / "data/full_runtime_plan.json"), files=len(rows), external_assets=external,
        server_base=SERVER_BASE, execute_command=execute, local_plan_only_exit_code=result.returncode,
        server_connections=0, model_calls=0, scoring_runs=0, training_runs=0,
        candidate_source_sha256=expected_sources,
        source_sha256={p.relative_to(ROOT).as_posix(): sha(p) for p in
            (Path(__file__), EXP / "code/server_batch.py", EXP / "code/transport.py", HELPERS / "public_heads_batch.py")},
        external_server_presence="Unverified this round; verify paths and SHA after authorized startup")
    save(args.output / "receipt.json", receipt)
    save(EXP / "analysis/packet_preparation_v001.json", receipt)
    save(args.output / "job.json", dict(server_base=SERVER_BASE, archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive),
        verify_command=["python", "-B", "code/server_batch.py", "--bundle-root", ".", "--output", "../deploy_plan_only"],
        execute_command=execute, status_paths=["runs/dual_scope_v001/batch_receipt.json"], timeout_seconds=1800))
    print(json.dumps(dict(completed=True, files=len(rows), external_assets=len(external),
        archive_bytes=archive.stat().st_size, archive_sha256=sha(archive), plan_only_exit_code=0,
        model_calls=0, server_connections=0)))


if __name__ == "__main__":
    main()
