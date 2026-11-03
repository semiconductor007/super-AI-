"""Explicit label-free smoke payload, byte verification and safe fresh unpack."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import stat
import subprocess
import sys
import zipfile

from build_evidence_plan import EXP, ROOT, SOURCE_FILES, SMOKE_IDS, PUBLIC_WEIGHTS, load, save, sha, require, relative, contained

CODE_FILES = ("build_evidence_plan.py", "server_evidence_batch.py", "package_evidence.py", "server_transport.py")
ARCHIVE = EXP / "cache/native_evidence_smoke_v001.zip"
RECEIPT = EXP / "cache/payload_receipt_v001.json"
PLAN_SHA = "a5f96b17ae6919c6efaba1fb5643ff876a69e484258a53b03625f55a9243ea08"


def verify_bundle(base):
    manifest = load(base / "PAYLOAD_MANIFEST.json")
    require(manifest["schema"] == "native_evidence_smoke_payload.v1", "Wrong payload schema")
    names = set()
    for row in manifest["files"]:
        require(row["path"] not in names, "Duplicate payload path")
        names.add(row["path"])
        p = contained(base, row["path"])
        require(p.is_file() and not p.is_symlink() and p.stat().st_size == row["bytes"] and sha(p) == row["sha256"],
                "Changed payload member: " + row["path"])
    plan = load(base / "data/evidence_plan_v001.json")
    protocol = load(base / "data/evidence_protocol_v001.json")
    require(sha(base / "data/evidence_plan_v001.json") == PLAN_SHA and plan["smoke_video_ids"] == SMOKE_IDS,
            "Frozen smoke plan differs")
    require(protocol["inputs"]["smoke_video_ids"] == SMOKE_IDS and protocol["inputs"]["smoke_native_frames"] == 3080
            and protocol["inputs"]["smoke_candidate_windows_maximum"] == 143, "Protocol smoke scope mismatch")
    require(protocol["budget"]["whole_batch_timeout_seconds"] == 1200 and protocol["budget"]["automatic_retries"] == 0
            and protocol["budget"]["automatic_full121_expansion"] is False, "Protocol execution bounds differ")
    require(protocol["geometry"]["registration_workers"] == 1 and protocol["geometry"]["opencv_threads"] == 1
            and protocol["geometry"]["torch_threads"] == 2, "Frozen resource configuration differs")
    for source in plan["source_data"].values():
        require(sha(base / source["bundle_path"]) == source["sha256"], "Input source identity differs")
    for weight in plan["public_weights"]:
        require(sha(base / weight["bundle_path"]) == weight["sha256"], "Public weight SHA differs")
    media_names = {v["bundle_media_path"] for v in plan["videos"] if v["selected_for_first_smoke"]}
    require({n for n in names if n.startswith("input/")} == media_names and len(media_names) == 10, "Only smoke media may be bundled")
    expected_runtime = {n.removeprefix("version/") for n in names if n.startswith("version/")}
    actual_runtime = {p.relative_to(base / "version").as_posix() for p in (base / "version").rglob("*") if p.is_file()}
    require(actual_runtime == expected_runtime, "Unsealed extra runtime file")
    require(not any(any(word in name.lower() for word in ("timeline", "targets", "gt_public", "table_epoch4", "temporal_best", "ds_unified", "contact_pair"))
                    for name in names), "Forbidden labels or legacy model in payload")
    return manifest, plan


def sources():
    plan = load(EXP / "data/evidence_plan_v001.json")
    require(sha(EXP / "data/evidence_plan_v001.json") == PLAN_SHA, "Plan changed")
    runtime = EXP / "versions/evidence_v001/participant"
    package = runtime / "pingpang/participant/native_dual_evidence_v001"
    require((package / "evidence.py").is_file() and (package / "models.py").is_file(), "New runtime is not ready")
    files = {}
    selected_sources = [*package.rglob("*"), runtime / "pingpang/participant/__init__.py"]
    for p in selected_sources:
        if p.is_file():
            require(not p.is_symlink() and "__pycache__" not in p.parts and p.suffix != ".pyc", "Unsealed runtime cache/symlink")
            files["version/participant/" + p.relative_to(runtime).as_posix()] = p
    for source in plan["source_data"].values():
        p = contained(ROOT, source["local_path"])
        require(sha(p) == source["sha256"], "Source changed")
        files[source["bundle_path"]] = p
    for video in plan["videos"]:
        if video["selected_for_first_smoke"]:
            p = contained(ROOT, video["local_media_path"])
            require(sha(p) == video["media_sha256"], "Smoke media changed")
            files[video["bundle_media_path"]] = p
    for weight in plan["public_weights"]:
        p = contained(ROOT, weight["local_path"])
        require(sha(p) == weight["sha256"] and p.name in PUBLIC_WEIGHTS, "Only author-public weights allowed")
        files[weight["bundle_path"]] = p
    for name in CODE_FILES:
        files["code/" + name] = EXP / "code" / name
    for name in ("evidence_plan_v001.json", "evidence_protocol_v001.json"):
        files["data/" + name] = EXP / "data" / name
    files["rules/AGENTS.md"] = ROOT / "AGENTS.md"
    require(all(p.is_file() for p in files.values()), "Required helper/protocol absent")
    return files


def unpack(archive, dest):
    require(not dest.exists(), "Fresh unpack destination required")
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        require(len(names) == len(set(names)) and z.testzip() is None, "ZIP duplicates/CRC failure")
        manifest = __import__("json").loads(z.read("PAYLOAD_MANIFEST.json"))
        expected = {r["path"]: r for r in manifest["files"]}
        require(set(names) == set(expected) | {"PAYLOAD_MANIFEST.json"}, "ZIP inventory differs")
        for name in names:
            relative(name)
            require(stat.S_IFMT(z.getinfo(name).external_attr >> 16) in (0, stat.S_IFREG), "Nonregular ZIP member")
            blob = z.read(name)
            if name in expected:
                row = expected[name]
                require(len(blob) == row["bytes"] and hashlib.sha256(blob).hexdigest() == row["sha256"], "ZIP member SHA mismatch")
        dest.mkdir(parents=True)
        for name in names:
            p = contained(dest, name)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("xb") as stream:
                stream.write(z.read(name))
    return verify_bundle(dest)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check-bundle", type=Path)
    ap.add_argument("--unpack-archive", type=Path)
    ap.add_argument("--unpack-to", type=Path)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check_bundle:
        doc, plan = verify_bundle(a.check_bundle.resolve())
        print(__import__("json").dumps({"verified_files": len(doc["files"]), "smoke_videos": len(SMOKE_IDS), "model_calls": 0}))
        return 0
    if a.unpack_archive:
        require(a.unpack_to is not None, "Unpack requires destination")
        unpack(a.unpack_archive, a.unpack_to)
        return 0
    files = sources()
    if a.check:
        print(__import__("json").dumps({"source_files": len(files), "bytes": sum(p.stat().st_size for p in files.values()), "model_calls": 0, "ssh": 0}))
        return 0
    require(not ARCHIVE.exists() and not RECEIPT.exists(), "Preserve sealed package/receipt")
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"path": name, "bytes": p.stat().st_size, "sha256": sha(p)} for name, p in sorted(files.items())]
    doc = {"schema": "native_evidence_smoke_payload.v1", "created_utc": datetime.now(timezone.utc).isoformat(), "files": rows,
           "plan_sha256": PLAN_SHA, "protocol_sha256": sha(EXP / "data/evidence_protocol_v001.json"),
           "contains_GT_or_labels": False, "contains_old_team_weights": False, "model_calls": 0, "ssh": 0}
    with zipfile.ZipFile(ARCHIVE, "x", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for name, p in sorted(files.items()):
            z.write(p, name)
        z.writestr("PAYLOAD_MANIFEST.json", __import__("json").dumps(doc, ensure_ascii=False, indent=2) + "\n")
    run = EXP / "runs/plan_packet_v001"
    run.mkdir(parents=True, exist_ok=False)
    unpack(ARCHIVE, run / "fresh_unpack")
    command = [sys.executable, "-B", str(run / "fresh_unpack/code/server_evidence_batch.py"),
               "--bundle-root", str(run / "fresh_unpack"), "--output", str(run / "fresh_plan_only")]
    process = subprocess.run(command, text=True, encoding="utf-8", capture_output=True)
    save(run / "plan_only_command.json", {"argv": command, "exit_code": process.returncode})
    (run / "plan_only_console.log").write_text(process.stdout + process.stderr, encoding="utf-8")
    require(process.returncode == 0, "Fresh-unpack plan-only failed; preserve archive and failed run")
    for row in rows:
        require(sha(files[row["path"]]) == row["sha256"], "Source changed while packaging")
    receipt = {**doc, "archive": ARCHIVE.relative_to(EXP).as_posix(), "archive_sha256": sha(ARCHIVE),
               "archive_bytes": ARCHIVE.stat().st_size, "fresh_unpack_sha_verified": True, "fresh_plan_only_exit_code": 0,
               "source_files": [{**row, "local_source": files[row["path"]].relative_to(ROOT).as_posix()} for row in rows]}
    save(RECEIPT, receipt)
    print(__import__("json").dumps({k: receipt[k] for k in ("archive", "archive_sha256", "archive_bytes", "fresh_plan_only_exit_code")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
