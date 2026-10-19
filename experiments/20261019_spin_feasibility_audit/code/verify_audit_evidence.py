"""Read saved audit evidence without loading a model or contacting a server."""
import argparse
import hashlib
import json
import pickletools
import tarfile
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    experiments = args.workspace_root / "experiments"
    candidate = experiments / "20261018_p3_compact_diagnostics"
    manifest = read_json(candidate / "analysis/runtime_manifest.json")
    runtime = candidate / "versions/v001"
    for name, expected in manifest["files"].items():
        assert sha256(runtime / name) == expected, name

    weight = runtime / "participant/pingpang/participant/weights/z_auto/uplifting_ours.pt"
    weight_sha = sha256(weight)
    assert weight_sha == "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77"
    # Inspect pickle opcodes only: never unpickle, import torch, or instantiate models.
    with zipfile.ZipFile(weight) as archive:
        name = next(n for n in archive.namelist() if n.endswith("/data.pkl"))
        ops = list(pickletools.genops(archive.read(name)))
    metadata = {}
    for key, expected in {"name": "connectstage", "size": "large",
                          "tabletoken_mode": "dynamic", "time_rotation": "new",
                          "transform_mode": "global"}.items():
        for index, (_, value, _) in enumerate(ops):
            if value == key:
                following = [v for _, v, _ in ops[index + 1:index + 5] if isinstance(v, str)]
                if following and following[0] == expected:
                    metadata[key] = expected
                    break
        assert metadata.get(key) == expected, key

    event_root = experiments / "20261016_event_verifier"
    split = read_json(event_root / "analysis/split.json")
    assert split["counts"] == {"train": 88, "development": 33, "confirmation": 33}
    retained = read_json(event_root / "analysis/pilot_v001_collection/retained_server_diagnostics.json")
    intake = read_json(experiments / "20261018_p1_runtime_intake/analysis/intake_receipt.json")
    evidence_archive = Path(intake["evidence_archive"])
    assert sha256(evidence_archive) == intake["evidence_sha256"]
    with tarfile.open(evidence_archive) as archive:
        names = archive.getnames()
        controls = sorted(n for n in names if n.startswith("runs/P1/control_A/diagnostics/") and n.endswith("_events.json"))
        assert len(controls) == 15
        coverage = {}
        for name in controls:
            payload = json.load(archive.extractfile(name))
            auto = payload["automatic_z"]
            coverage[Path(name).name] = {
                "raw_detections": "raw_detections" in payload,
                "reference_review": "reference_review" in auto,
                "registration": "registration" in auto,
                "status": auto.get("status"),
            }
            assert coverage[Path(name).name]["raw_detections"]
        assert "code/verify_position_equivalence.py" in names

    result = {
        "status": "passed", "started_at": started,
        "finished_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "scope": "Saved artifact hashes, safe checkpoint metadata inspection and input inventory only",
        "reviewed_candidate_commit": "6ba55c3a1997fafda9c556b2648799a68d539e99",
        "runtime_manifest_files_verified": len(manifest["files"]),
        "weight_sha256": weight_sha, "weight_metadata": metadata,
        "split_counts": split["counts"], "independence": split["independence"],
        "retained_server_diagnostic_files": len(retained["files"]),
        "retained_scope": retained["scope"],
        "local_feature_npz": len(list((event_root / "runs/pilot_v001_features/features").glob("*.npz"))),
        "local_raw_diagnostics_present": (event_root / "runs/pilot_v001_features/diagnostics").exists(),
        "p1_archive_sha256": intake["evidence_sha256"], "p1_control_input_inventory": coverage,
        "window_reconstruction_executed": False,
        "new_training_runs": 0, "new_training_epochs": 0,
        "new_model_forwards": 0, "new_full_inference_runs": 0,
        "server_connections": 0, "performance_or_accuracy_measured": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"status": result["status"], "runtime_files": result["runtime_manifest_files_verified"],
                      "weight_metadata": metadata, "new_model_forwards": 0}, ensure_ascii=False))


if __name__ == "__main__":
    main()
