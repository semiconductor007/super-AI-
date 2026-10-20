"""Assemble existing evidence and runtime assets; never execute model code."""
from datetime import datetime
from pathlib import Path
import hashlib
import json
import zipfile

ROOT = Path("D:/mCloudDownload")
EXP = ROOT / "experiments/20261020_team_three_tracks_handoff"
INTAKE = ROOT / "experiments/20261020_ds_generalization_intake"
AUDIT = INTAKE / "received_teammate_audit/20261020_DS两项工作审计交付"
BASE = ROOT / "experiments/20261018_p3_compact_diagnostics"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8-sig"))


def main():
    delivery = EXP / "delivery"
    delivery.mkdir(exist_ok=True)
    output = delivery / "三项任务_证据与完整基线_20261020_v002.zip"
    if output.exists():
        raise FileExistsError(output)
    packed, provenance = {}, {}

    def add(name, data, source, expected=None):
        digest = sha(data)
        if expected is not None and digest != expected:
            raise ValueError(f"Input identity mismatch: {source}")
        if name in packed and packed[name] != data:
            provenance.setdefault(name, {})["previous_sha256"] = sha(packed[name])
        packed[name] = data
        provenance.setdefault(name, {}).update(source=source, sha256=digest)

    def add_local(path, name=None, expected=None):
        rel = path.relative_to(ROOT).as_posix()
        add(name or ("project/" + rel), path.read_bytes(), rel, expected)

    old_zip = INTAKE / "delivery/DS两项工作_队友审计交接_20261020.zip"
    assert sha(old_zip.read_bytes()) == "fc66ea40f3710ef491dc51d5d6981e20504f4b140819498250bfa27609370ea2"
    with zipfile.ZipFile(old_zip) as z:
        old_manifest = json.loads(z.read("文件清单与外部资产.json"))
        expected = {x["path"]: x["sha256"] for x in old_manifest["files"]}
        for name in z.namelist():
            if name.startswith("project/") and not name.endswith("/"):
                add(name, z.read(name), "original_evidence_zip:" + name, expected[name])

    # Inventory all DS work, including explicit reasons for files not repacked.
    ds_inventory = []
    for p in sorted((ROOT / "deepseek_audit").rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT).as_posix()
        excluded = "__pycache__" in p.parts or p.suffix == ".pyc"
        video_copy = rel.startswith("deepseek_audit/20261020_pingpang_idea_review/data/public_videos/public_data/")
        reason = ("generated Python bytecode" if excluded else
                  "duplicate public video assets; official videos included below" if video_copy else None)
        data = p.read_bytes()
        ds_inventory.append(dict(path=rel, bytes=len(data), sha256=sha(data),
                                 included=reason is None, omitted_reason=reason))
        if reason is None:
            add("project/" + rel, data, rel)

    # Preserve the returned review exactly, including its own original evidence ZIP.
    for p in sorted(AUDIT.rglob("*")):
        if p.is_file():
            add_local(p, "teammate_audit/" + p.relative_to(AUDIT).as_posix())

    runtime = read(BASE / "analysis/runtime_manifest.json")["files"]
    for rel, expected in runtime.items():
        add_local(BASE / "versions/v001" / rel, expected=expected)
    for rel in ("README.md", "EXTERNAL_ASSETS.json", "analysis/runtime_manifest.json",
                "analysis/verification.json"):
        add_local(BASE / rel)

    official = ROOT / "participant.zip"
    official_sha = sha(official.read_bytes())
    assert official_sha == "93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052"
    public_manifest = read(ROOT / "participant/pingpang/public_data/manifest.json")
    expected_paths = {v["path"] for v in public_manifest["videos"]}
    found = set()
    with zipfile.ZipFile(official) as z:
        for info in z.infolist():
            name = info.filename
            if not info.flag_bits & 0x800:
                try:
                    name = name.encode("cp437").decode("utf-8")
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
            prefix = "participant/pingpang/public_data/"
            if name.startswith(prefix) and name[len(prefix):] in expected_paths:
                found.add(name[len(prefix):])
                add("project/" + name, z.read(info), "participant.zip:" + name)
    assert found == expected_paths
    for name in ("manifest.json", "gt_public.jsonl"):
        add_local(ROOT / "participant/pingpang/public_data" / name)
    duplicate_prefix = "deepseek_audit/20261020_pingpang_idea_review/data/public_videos/public_data/"
    for row in ds_inventory:
        if row["path"].startswith(duplicate_prefix):
            replacement = "project/participant/pingpang/public_data/" + row["path"][len(duplicate_prefix):]
            assert sha(packed[replacement]) == row["sha256"], row["path"]
            row["equivalent_in_package"] = replacement

    dataset = read(ROOT / "experiments/20261016_event_verifier/prepared/dataset.json")
    train_zip = ROOT / "pp_train_data.zip"
    train_sha = sha(train_zip.read_bytes())
    selected = [v for v in dataset["videos"] if v["video_id"] in {"08_004", "11_001", "12_001"}]
    assert len(selected) == 3
    with zipfile.ZipFile(train_zip) as z:
        for v in selected:
            add("project/" + v["video_path"], z.read(v["video_path"]),
                "pp_train_data.zip:" + v["video_path"], v["video_sha256"])

    for name in ("AGENTS.md", "STATUS.md", "README.md", "赛题详情.md"):
        add_local(ROOT / name)
    for p in EXP.rglob("*"):
        if p.is_file() and "delivery" not in p.relative_to(EXP).parts and "__pycache__" not in p.parts:
            add_local(p)
    for name in ("先读_三项任务与验收.md", "DS材料索引与证据边界.md", "校验交接包.py"):
        add_local(EXP / name, name)

    metadata = dict(
        created_at=datetime.now().astimezone().isoformat(),
        purpose="Three-track teammate implementation handoff; not a submission image",
        candidate_commit="6ba55c3a1997fafda9c556b2648799a68d539e99",
        entry="participant.contact_position_v001.solution:Solution",
        runtime_files_verified=len(runtime),
        public_videos=15, training_review_videos=3, cached_segments=230,
        prior_evidence_zip_sha256=sha(old_zip.read_bytes()),
        returned_audit_zip_sha256=sha((ROOT / "20261020_DS两项工作审计交付.zip").read_bytes()),
        ds_inventory=ds_inventory,
        external_assets=[
            dict(path="pp_train_data.zip", bytes=train_zip.stat().st_size, sha256=train_sha,
                 use="Remaining 151 original training videos only if needed; 3 review videos included"),
            dict(path="participant.zip", bytes=official.stat().st_size, sha256=official_sha,
                 use="Original official archive; current runtime and all pingpang public videos included"),
            dict(path="official fixed runtime / GPU / TensorRT engines", sha256=None,
                 use="Environment supplied by platform; not contained or validated by this handoff"),
        ],
        files=[dict(path=name, bytes=len(data), **provenance[name])
               for name, data in sorted(packed.items())],
    )
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=4) as z:
        for name, data in sorted(packed.items()):
            z.writestr(name, data)
        z.writestr("交付清单.json", json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8"))
    with zipfile.ZipFile(output) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist())) == len(packed) + 1
        for item in metadata["files"]:
            assert sha(z.read(item["path"])) == item["sha256"], item["path"]
    receipt = dict(
        status="verified", archive=output.relative_to(ROOT).as_posix(),
        bytes=output.stat().st_size, sha256=sha(output.read_bytes()), members=len(packed) + 1,
        runtime_files_verified=len(runtime), public_videos=15, training_review_videos=3,
        ds_files_inventoried=len(ds_inventory),
        ds_files_included=sum(x["included"] for x in ds_inventory),
        ds_files_omitted=sum(not x["included"] for x in ds_inventory),
        verification="All member SHA256, ZIP CRC, runtime SHA and selected training video SHA",
        algorithm_changes=0, model_forwards=0, training_runs=0, ssh_connections=0,
    )
    (delivery / "打包回执.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
