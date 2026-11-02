"""Build the isolated S0/P1 runtime from byte-verified local archives only.

No downloads, dataset reads, environment changes, or overwrite of old versions.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
import zipfile

OFFICIAL_SHA256 = "93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052"
DELIVERY_SHA256 = "62e40485fbd1569aeeaf4387c834fcadbed386a1f891b8dc71f5809713a5cb75"
SOURCE_PREFIX = "shared_start_v002/"
ADDITIONS = ("official_reference.py", "official_entry.py", "p1_entry.py", "native_time.py", "runtime_backend.py")
SHIM = b'"""Basketball keeps the unchanged official reference for joint entry compatibility."""\nfrom .solution import Solution\n'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def build(official_zip, delivery_zip, destination, receipt_path):
    archives = {}
    for kind, path, expected in (("official", official_zip, OFFICIAL_SHA256), ("delivery01", delivery_zip, DELIVERY_SHA256)):
        actual = file_digest(path)
        if actual != expected:
            raise ValueError(f"{kind} archive SHA256 mismatch: {actual}")
        archives[kind] = {"path": str(path.resolve()), "sha256": actual, "bytes": path.stat().st_size}
    if destination.exists():
        raise FileExistsError(f"Refusing existing version: {destination}")
    staged = {}
    origins = {}
    excluded = []
    with zipfile.ZipFile(official_zip) as oz, zipfile.ZipFile(delivery_zip) as dz:
        for item in oz.infolist():
            if item.is_dir():
                continue
            p = PurePosixPath(item.filename)
            if p.is_absolute() or ".." in p.parts or p.parts[0] != "participant":
                raise ValueError(f"Unsafe archive member: {item.filename}")
            rel = str(p.relative_to("participant"))
            # Runtime inputs are explicit external datasets; do not duplicate public GT/videos.
            if "public_data" in p.parts or len(p.parts) > 1 and p.parts[1] in ("input", "output"):
                excluded.append({"member": item.filename, "reason": "dataset/history is external to runtime", "bytes": item.file_size})
                continue
            if rel in staged:
                raise ValueError(f"Duplicate member: {rel}")
            staged[rel] = oz.read(item)
            origins[rel] = {"kind": "official_original", "archive": "official", "member": item.filename}
        package = json.loads(dz.read(SOURCE_PREFIX + "PACKAGE_MANIFEST.json"))
        expected = {row["path"]: row for row in package["files"]}
        seal = json.loads(dz.read(SOURCE_PREFIX + "official_p1/IMPLEMENTATION_SEAL.json"))
        addition_proofs = []
        for name in ADDITIONS:
            src = "official_p1/project/participant/" + name
            data = dz.read(SOURCE_PREFIX + src)
            h = digest(data)
            if h != expected[src]["sha256"] or len(data) != expected[src]["bytes"]:
                raise ValueError(f"Package manifest mismatch: {src}")
            if h != seal["files"]["project/participant/" + name]:
                raise ValueError(f"Implementation seal mismatch: {src}")
            rel = "pingpang/participant/" + name
            if rel in staged:
                raise ValueError(f"Addition would overwrite original: {rel}")
            staged[rel] = data
            origins[rel] = {"kind": "teammate_sealed_source", "archive": "delivery01", "member": SOURCE_PREFIX + src}
            addition_proofs.append({"path": rel, "sha256": h, "package_manifest_match": True, "implementation_seal_match": True})
        if staged["pingpang/participant/official_reference.py"] != staged["pingpang/participant/solution.py"]:
            raise ValueError("Official reference differs from original default")
        for name in ("official_entry.py", "p1_entry.py"):
            rel = "basketball/participant/" + name
            if rel in staged:
                raise ValueError(f"Shim would overwrite original: {rel}")
            staged[rel] = SHIM
            origins[rel] = {"kind": "new_basketball_shim", "behavior": "from .solution import Solution; unchanged original basketball"}
        protections = []
        for task in ("pingpang", "basketball"):
            official_integrity = json.loads(staged[task + "/.integrity.json"])["protected"]
            for rel, h in official_integrity.items():
                actual = digest(staged[task + "/" + rel])
                if actual != h:
                    raise ValueError(f"Original integrity mismatch: {task}/{rel}")
                protections.append({"path": task + "/" + rel, "sha256": actual, "matches_official_integrity": True})
    destination.mkdir(parents=True)
    runtime = destination / "participant"
    manifest = []
    for rel, data in sorted(staged.items()):
        target = runtime / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        if digest(target.read_bytes()) != digest(data):
            raise IOError(f"Post-copy mismatch: {target}")
        manifest.append({"path": rel, "bytes": len(data), "sha256": digest(data), "source": origins[rel]})
    write_json(destination / "runtime_manifest.json", {"schema_version": 1, "root": "participant", "files": manifest})
    meta = {"research_baseline": "S1 official + P1", "control": "S0 official", "entrypoints": {"S0": "participant.official_entry:Solution", "S1": "participant.p1_entry:Solution"}, "default_solution": "unchanged official original", "basketball": "both explicit entries alias unchanged original Solution", "final_submission_selected": False, "independent_generalization_claimed": False, "official_gpu_acceptance_complete": False, "source_release": "shared_start_20261026_v002", "known_algorithm_boundaries": ["MIN_GAP=10 input frames, not a time interval", "P1 fallback within 80ms and at most 2 valid trajectory points per side", "fall/rise amplitudes 2/1 native image pixels", "last_emit shared by original and fallback; fallback may suppress a later original event", "native PTS supported; no fixed-25FPS guarantee or admission rule"]}
    write_json(destination / "BASELINE.json", meta)
    receipt = {"created_utc": datetime.now(timezone.utc).isoformat(), "archives": archives, "destination": str(destination.resolve()), "runtime_file_count": len(manifest), "runtime_bytes": sum(row["bytes"] for row in manifest), "all_original_runtime_files_unchanged": True, "original_file_count": sum(row["source"]["kind"] == "official_original" for row in manifest), "sealed_additions": addition_proofs, "new_basketball_shim_count": 2, "official_protected_files": protections, "excluded_original_data_files": excluded, "official_reference_equals_original_default": True, "weights": [r for r in manifest if "/weights/" in r["path"]], "runtime_manifest_sha256": file_digest(destination / "runtime_manifest.json"), "training_runs": 0, "gpu_runs": 0}
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    write_json(receipt_path, receipt)
    print(json.dumps({"runtime_files": len(manifest), "runtime_bytes": receipt["runtime_bytes"], "original_files_unchanged": receipt["original_file_count"], "sealed_additions": len(addition_proofs), "receipt": str(receipt_path)}, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--official-zip", required=True, type=Path)
    ap.add_argument("--delivery-zip", required=True, type=Path)
    ap.add_argument("--destination", required=True, type=Path)
    ap.add_argument("--receipt", required=True, type=Path)
    a = ap.parse_args()
    build(a.official_zip, a.delivery_zip, a.destination, a.receipt)
