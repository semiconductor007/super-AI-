"""Read-only identity audit; stdlib only, no imports of audited code or models.

Only the two author-public weights are opened as bytes. Team table/event-head
weights, datasets, labels and prediction payloads are outside this allowlist.
An identity pass is not a model-load, CUDA-compatibility or accuracy result.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path, PurePosixPath
import sys
import time
import zipfile

RUNTIME = Path("experiments/20261021_static_revisit/versions/v001/participant")
MANIFEST = Path("experiments/20261021_static_revisit/runtime_manifest.json")
MANIFEST_SHA = "4941924442c8156c07504a053e8c5ebc3e00b17eec375720ba936689f3f5ec68"
PUBLIC_WEIGHTS = {
    "pingpang/participant/weights/z_auto/table_keypoints_b2.pt": (
        "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df", 99028986,
        "experiments/20261014_z_table_keypoints/analysis/weight_receipt.json",
        "09abdce3901a5ec3a4f5443b7355ccdf1137b625333097c2ebc3c1ed89b28f2d",
        "weights/inference_tabledetection/segformerpp_b2/model.pt"),
    "pingpang/participant/weights/z_auto/uplifting_ours.pt": (
        "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77", 8328966,
        "experiments/20261015_z_auto_trial/analysis/weight_receipt.json",
        "837bf192d4216e0d1a1f005236b3c4535a2c2f3b2b278e32f7ffbf390683ce70",
        "weights/inference_uplifting/ours/model.pt"),
}
PUBLIC_ARCHIVE_URL = "https://mediastore.rz.uni-augsburg.de/get/TL7oQRStHG/"
SOURCE_PREFIX = "pingpang/participant/z_auto_v001/"
EXTRA_SOURCES = {
    "pingpang/participant/contact_position_v001/position.py",
    "pingpang/participant/contact_pair_v001/features.py",
}
DEPENDENCIES = SOURCE_PREFIX + "runtime_dependencies.zip"
DEPENDENCIES_SHA = "bc8c44f5159c9d4077bb7730a35f68470735a3320516227c7a219847b49506d2"
FORBIDDEN_WEIGHT_NAMES = ["table_epoch4.pth", "temporal_best.pth", "old DS/TCN checkpoints"]


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verified_file(root, rel, expected_sha, expected_bytes=None):
    path = root / rel
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Not a contained regular file: {rel}")
    size = path.stat().st_size
    actual = digest(path)
    if actual != expected_sha or (expected_bytes is not None and size != expected_bytes):
        raise ValueError(f"Identity mismatch: {rel}")
    return {"path": str(rel).replace("\\", "/"), "bytes": size, "sha256": actual}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = args.workspace.resolve()
    out = args.output.resolve()
    required_root = root / "experiments/20261103_dual_path_rebuild/runs"
    if not out.is_relative_to(required_root) or out == required_root:
        raise ValueError("Output must be a fresh child of this experiment's runs directory")
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    receipt = {
        "schema": "dual_path_public_asset_identity.v1",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "passed": False,
        "checker_sha256": digest(Path(__file__)),
        "python": sys.version,
        "runtime_root": RUNTIME.as_posix(),
        "operations": {"model_loads": 0, "model_forwards": 0, "training_runs": 0,
                       "server_connections": 0, "network_requests": 0,
                       "protected_payload_reads": 0, "label_reads": 0,
                       "prediction_reads": 0, "audited_module_imports": 0},
        "excluded_weights": FORBIDDEN_WEIGHT_NAMES,
        "assets": [], "source_syntax_checks": 0,
        "limitations": ["Byte identity and Python syntax only; no model deserialization or CUDA check.",
                        "Author-public provenance does not certify upstream training-data non-overlap.",
                        "Legacy source identity is not approval to reuse its rules or time conversion."]}
    try:
        receipt["runtime_manifest"] = verified_file(root, MANIFEST, MANIFEST_SHA)
        rows = json.loads((root / MANIFEST).read_text(encoding="utf-8"))["files"]
        by_path = {r["path"]: r for r in rows}
        if len(by_path) != len(rows):
            raise ValueError("Duplicate runtime-manifest paths")
        selected = {p for p in by_path if p.startswith(SOURCE_PREFIX) and p.endswith(".py")}
        selected |= EXTRA_SOURCES | {DEPENDENCIES}
        selected |= {SOURCE_PREFIX + "vendor/UPLIFTING_LICENSE.txt",
                     SOURCE_PREFIX + "vendor/SEGFORMER_LICENSE.txt"}
        selected |= set(PUBLIC_WEIGHTS)
        if not EXTRA_SOURCES <= set(by_path) or not all(p in by_path for p in selected):
            raise ValueError("Missing explicitly required source")
        for rel in sorted(selected):
            row = by_path[rel]
            item = verified_file(root, RUNTIME / rel, row["sha256"], row["bytes"])
            item["runtime_relative_path"] = rel
            if rel in PUBLIC_WEIGHTS:
                sha, size, rec, rec_sha, member = PUBLIC_WEIGHTS[rel]
                if item["sha256"] != sha or item["bytes"] != size:
                    raise ValueError("Non-public checkpoint identity")
                verified_file(root, Path(rec), rec_sha)
                provenance = json.loads((root / rec).read_text(encoding="utf-8"))
                if (provenance["sha256"] != sha or provenance["bytes"] != size or
                        provenance["member"] != member or
                        provenance["source_url"] != PUBLIC_ARCHIVE_URL or
                        provenance.get("zip_crc_checked") is not True):
                    raise ValueError("Public checkpoint receipt mismatch")
                item.update(kind="author_public_weight_bytes_only", source_receipt=rec,
                            source_receipt_sha256=rec_sha, public_archive_member=member)
            elif rel.endswith(".py"):
                ast.parse((root / RUNTIME / rel).read_text(encoding="utf-8"), filename=rel)
                receipt["source_syntax_checks"] += 1
                item["kind"] = "source_not_executed"
            else:
                item["kind"] = "dependency_archive" if rel == DEPENDENCIES else "license"
            receipt["assets"].append(item)
        if digest(root / RUNTIME / DEPENDENCIES) != DEPENDENCIES_SHA:
            raise ValueError("Dependency zip identity mismatch")
        with zipfile.ZipFile(root / RUNTIME / DEPENDENCIES) as archive:
            names = archive.namelist()
            if len(names) != len(set(names)):
                raise ValueError("Duplicate dependency-archive members")
            for name in names:
                path = PurePosixPath(name)
                if path.is_absolute() or ".." in path.parts or "\\" in name or ":" in name:
                    raise ValueError("Unsafe dependency-archive path")
                if path.suffix.lower() in {".pyd", ".so", ".dll", ".exe", ".pyc"}:
                    raise ValueError("Unexpected compiled dependency member")
            if archive.testzip() is not None:
                raise ValueError("Dependency CRC failure")
            versions = []
            for name in names:
                if name.endswith(".dist-info/METADATA"):
                    lines = archive.read(name).decode("utf-8").splitlines()
                    versions.append({k: next(v.split(": ", 1)[1] for v in lines if v.startswith(k + ": "))
                                     for k in ("Name", "Version")})
            receipt["dependency_archive"] = {"sha256": DEPENDENCIES_SHA, "members": len(names),
                                               "crc_passed": True, "declared_versions": versions,
                                               "extracted": False, "imported": False}
        receipt.update(passed=True, run_status="completed", assets_verified=len(receipt["assets"]),
                       public_weights_verified=len(PUBLIC_WEIGHTS), gpu_ready=False)
        code = 0
    except Exception as exc:
        receipt.update(run_status="failed", error=f"{type(exc).__name__}: {exc}")
        code = 1
    receipt.update(finished_utc=datetime.now(timezone.utc).isoformat(),
                   wall_seconds=time.perf_counter()-start, exit_code=code)
    with (out / "receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"passed": receipt["passed"], "receipt": str(out / "receipt.json"),
                      "assets_verified": receipt.get("assets_verified"),
                      "error": receipt.get("error")}, ensure_ascii=False))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
