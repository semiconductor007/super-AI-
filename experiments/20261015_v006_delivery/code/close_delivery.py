"""Archive unchanged tested payload with an explicit evidence-retrieval limitation."""
import hashlib
import json
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

WORKSPACE = Path(__file__).resolve().parents[3]
EXPERIMENT = WORKSPACE / "experiments/20261015_v006_delivery"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    version = EXPERIMENT / "versions/v001"
    manifest_bytes = (version / "source_manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    expected = dict(manifest["small_files"])
    expected["source_manifest.json"] = sha(manifest_bytes)
    expected.update({a["path"]: a["sha256"] for a in manifest["assets"]})
    for name, digest in expected.items():
        assert sha((version / name).read_bytes()) == digest, name

    source = EXPERIMENT / "delivery/交付候选_v006_待联合验收_v002.zip"
    assert sha(source.read_bytes()) == "29b9741ce1e33285fd8d04d4d22ccbebf65dd0d4a3d8e11ac86b9621d44b9df5"
    output = EXPERIMENT / "delivery/v006_本地收尾归档_20261015.zip"
    assert not output.exists(), "Never overwrite an existing archive"
    prefix = "v006_delivery_v001/"
    note = (EXPERIMENT / "收尾说明.md").read_bytes()
    observed = (EXPERIMENT / "analysis/session_observed_completion.json").read_bytes()
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(
        output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1
    ) as new:
        assert len(old.infolist()) == len(expected) == 130
        for item in old.infolist():
            assert item.filename.startswith(prefix)
            relative = item.filename[len(prefix):]
            data = old.read(item)
            assert sha(data) == expected[relative], relative
            new.writestr(item, data)
        new.writestr(prefix + "收尾说明.md", note)
        new.writestr(prefix + "收尾状态.json", observed)

    with zipfile.ZipFile(output) as packaged, zipfile.ZipFile(WORKSPACE / "participant.zip") as official:
        assert len(packaged.infolist()) == 132
        for name, digest in expected.items():
            assert sha(packaged.read(prefix + name)) == digest, name
        for name in ["participant/run_all.sh", "participant/pingpang/run.sh", "participant/basketball/run.sh"]:
            actual = packaged.getinfo(prefix + name).external_attr >> 16 & 0o777
            assert actual == (official.getinfo(name).external_attr >> 16 & 0o777), name
        assert packaged.read(prefix + "收尾说明.md") == note
        assert packaged.read(prefix + "收尾状态.json") == observed
    receipt = {
        "status": "archived_no_new_experiments_scheduled",
        "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "package_relative_path": output.relative_to(WORKSPACE).as_posix(),
        "package_bytes": output.stat().st_size,
        "package_sha256": sha(output.read_bytes()),
        "members": 132,
        "original_130_payload_members_byte_exact": True,
        "official_script_execute_modes_preserved": True,
        "tested_source_manifest_sha256": sha(manifest_bytes),
        "inference_code_weights_and_configuration_changed": False,
        "added_members": ["收尾说明.md", "收尾状态.json"],
        "server_raw_results_downloaded": False,
        "official_submission_ready_certified": False,
        "actual_platform_submission_performed": False,
        "teammate_merge_or_adoption_performed": False,
    }
    (EXPERIMENT / "analysis/closeout_receipt.json").write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
