"""Prepare isolated restoration of the one audited changed rules file, then a new ABBA packet."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import zipfile

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
ORIGINAL_SOURCE = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/public_v001/bundle"
RESTORE_BASE = "/mnt/storage/experiments/20261104_heads_worker_cost/server_batches/source_restore_v001"
RESTORED_SOURCE = RESTORE_BASE + "/bundle"
NEW_BASE = "/mnt/storage/experiments/20261104_heads_worker_cost/server_batches/cost_v002"
OLD_MANIFEST_SHA = "6f4a879831f46ef6c7be38bf782e5722597e55283c1cd165e8b00e4110632c22"
ORIGINAL_ZIP_SHA = "23b77053050d609f327ae239a0a66ebd97013416068bc1fd7e6a1adc7d4773b0"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_new(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source-audit", required=True, type=Path)
    ap.add_argument("--restore-output", required=True, type=Path)
    ap.add_argument("--packet-output", required=True, type=Path)
    a = ap.parse_args()
    journal = json.loads(a.source_audit.read_text(encoding="utf-8"))
    if journal["exit_code"] != 0:
        raise ValueError("Source audit did not complete")
    audit = json.loads(journal["stdout"].strip().splitlines()[-1])
    if (audit["read_only"] is not True or audit["manifest_sha256"] != OLD_MANIFEST_SHA or
            audit["members"] != 97 or audit["verified_members"] != 96 or
            [r["path"] for r in audit["differences"]] != ["rules/AGENTS.md"]):
        raise ValueError("Recovery requires exactly the independently observed rules-only mismatch")
    output = a.restore_output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    original = WORK / "experiments/20261103_heads_runtime_and_3d/runs/runtime_public_payload_v001/public_heads_payload_v001.zip"
    if sha(original) != ORIGINAL_ZIP_SHA:
        raise ValueError("Original frozen ZIP identity differs")
    with zipfile.ZipFile(original) as z:
        blob = z.read("PAYLOAD_MANIFEST.json")
        if hashlib.sha256(blob).hexdigest() != OLD_MANIFEST_SHA:
            raise ValueError("Original frozen manifest differs")
        rows = json.loads(blob)["files"]
        uploaded = [r for r in rows if r["path"] == "rules/AGENTS.md"]
        reused = [dict(**r, source_path=r["path"]) for r in rows if r["path"] != "rules/AGENTS.md"]
        if len(reused) != 96 or len(uploaded) != 1 or set(audit["verified_paths"]) != {r["path"] for r in reused}:
            raise ValueError("Audit/source restoration partition differs")
        rule = z.read("rules/AGENTS.md")
        if len(rule) != uploaded[0]["bytes"] or hashlib.sha256(rule).hexdigest() != uploaded[0]["sha256"]:
            raise ValueError("Original rules ZIP member differs")
        archive = output / "source_restore_delta_v001.zip"
        with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as new:
            new.writestr("PAYLOAD_MANIFEST.json", blob)
            new.writestr("rules/AGENTS.md", rule)
    spec = dict(schema="heads_worker_source_restore.v1", old_server_root=ORIGINAL_SOURCE, new_server_root=RESTORE_BASE,
                old_manifest_sha256=OLD_MANIFEST_SHA, new_manifest_sha256=OLD_MANIFEST_SHA,
                delta_bytes=archive.stat().st_size, delta_sha256=sha(archive),
                delta_local_path=archive.relative_to(WORK).as_posix(), reuse=reused, upload=uploaded, new_member_count=97,
                original_zip_sha256=ORIGINAL_ZIP_SHA, source_audit_sha256=sha(a.source_audit),
                source_audit_path=a.source_audit.resolve().relative_to(EXP).as_posix(),
                original_source_mutated=False, inference_or_rule_change=False)
    save_new(output / "restore_spec_v001.json", spec)
    builder_path = EXP / "code/prepare_worker_packet.py"
    if sha(builder_path) != "5ba87546f2164031337e7f5ce33a4fb4b35bfc05236f3ff8c78f0a82b2bf8f93":
        raise ValueError("Prior pure packet builder changed")
    module_spec = importlib.util.spec_from_file_location("prior_packet_builder", builder_path)
    builder = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(builder)
    builder.SOURCE_SERVER, builder.TARGET_SERVER = RESTORED_SOURCE, NEW_BASE
    old_argv = sys.argv
    try:
        sys.argv = [str(builder_path), "--output", str(a.packet_output.resolve())]
        builder.main()
    finally:
        sys.argv = old_argv
    save_new(output / "preparation_receipt.json", dict(prepared=True, copied_original_members=96,
        restored_original_members=["rules/AGENTS.md"], delta_bytes=spec["delta_bytes"], delta_sha256=spec["delta_sha256"],
        restored_source_manifest_sha256=OLD_MANIFEST_SHA, source_audit_sha256=spec["source_audit_sha256"],
        old_source_changed=False, old_cost_batch_changed=False, model_runs=0, network_calls=0,
        new_source=RESTORED_SOURCE, new_batch=NEW_BASE, new_packet=str(a.packet_output.resolve())))
    print(json.dumps(dict(restoration_ready=True, source_delta_bytes=spec["delta_bytes"], new_packet=str(a.packet_output.resolve()))))


if __name__ == "__main__":
    main()
