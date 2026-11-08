"""Materialize a fixed, self-contained runtime tree without changing defaults.

This prepares files and checks imports/integrity only. It never calls prepare,
performs model inference, installs packages, downloads assets, or reads protected
evaluation data. An existing output is a hard error and is never removed.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "experiments/20261108_main_release_readiness"
BUNDLE = EXPERIMENT / "runs/packet_v001/bundle"
RECEIPT = EXPERIMENT / "analysis/prepare_release_receipt_v001.json"
OFFICIAL = ROOT / "participant.zip"
OFFICIAL_SHA = "93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052"
PARENT = ROOT / "experiments/20261108_table_module_refinement/runs/public_packet_original_v001"
PARENT_ARCHIVE = PARENT / "table_public15_abba.zip"
PARENT_SHA = "87f2c0986c042b9cc5b34343e6fffb75004c7f63aceb7a70f61a328276d6c7dc"
OVERLAY = PARENT / "bundle/version/participant"
ALIASES = EXPERIMENT / "versions/v001/participant"
ENTRYPOINT = "participant.release_main_v001:Solution"
LEARNED = {
    "dense_context_v001/model.pt": "3532c6512313ac201fc0f98a62ec0bb032b7edec477620fa505cf85a699383dd",
    "dense_context_v001/normalization.json": "ee3e9ba002b8a36add4f4e8988f1fda2d00b2e36a88d6e5b878a5b31bc8c0fa8",
    "event_window_v001/model.pt": "b6f495e2e13151dfd4877e86974b2fc42b34ac354596009dab940679de181eee",
    "event_window_v001/normalization.json": "418059c84f9d534fa707656e033ce220be52d1242895e814009cb7903a1b2b6e",
    "masked_gap_v001/model.json": "c9f616abe7aa1a5a592a607e0e1be3ba8873887c62ee3695c03499961ea742b3",
    "table_guard_v001/model_final.pth": "c117043ca77172536b144d87697687d609a0bbc871ba1d8621140f5ec8cc9a01",
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def safe_relative(name):
    path = PurePosixPath(name)
    require(not path.is_absolute() and ".." not in path.parts
            and "\\" not in name and ":" not in name,
            f"Unsafe archive path: {name}")
    return path


def official_member_path(item):
    # The hash-frozen official archive stores UTF-8 filename bytes without
    # setting ZIP's UTF-8 flag. Python's default CP437 interpretation is not
    # the original name. Recover those exact bytes and decode strictly; never
    # guess a filename from its appearance or edit a public manifest.
    name = (item.filename if item.flag_bits & 0x800 else
            item.filename.encode("cp437").decode("utf-8", errors="strict"))
    return safe_relative(name)


def cache_file(path):
    return "__pycache__" in path.parts or path.suffix == ".pyc"


def relative(path):
    return Path(path).relative_to(ROOT).as_posix()


def write_new_json(path, document):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(document, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def check_public_paths(task_root):
    data_root = task_root / "public_data"
    path = data_root / "manifest.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    rows = []
    for row in document["videos"]:
        candidate = data_root / safe_relative(row["path"])
        resolved = candidate.resolve()
        contained = resolved.is_relative_to(data_root.resolve())
        rows.append(dict(video_id=row["video_id"], path=row["path"],
                         contained=contained, exists=contained and candidate.is_file()))
    return dict(manifest=relative(path), videos=len(rows),
                all_resolvable=all(row["exists"] for row in rows),
                missing=[row for row in rows if not row["exists"]],
                manifest_changed=False, media_decoded=False)


def execute_check(task_root, arguments):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    process = subprocess.run([sys.executable, "-B", *arguments], cwd=task_root,
                             env=env, capture_output=True, text=True,
                             encoding="utf-8", errors="replace", timeout=90)
    return dict(command=[sys.executable, "-B", *arguments], cwd=relative(task_root),
                exit_code=process.returncode, stdout=process.stdout,
                stderr=process.stderr)


def main():
    started = datetime.now(timezone.utc).isoformat()
    require(not BUNDLE.exists(), f"Output exists; preserve it and use no overwrite: {BUNDLE}")
    require(not RECEIPT.exists(), f"Preparation receipt already exists: {RECEIPT}")
    require(sha(OFFICIAL) == OFFICIAL_SHA, "Official archive SHA256 mismatch")
    require(sha(PARENT_ARCHIVE) == PARENT_SHA, "Frozen parent archive SHA256 mismatch")

    sources = {}
    official_hashes = {}
    same_byte_overlays = []
    with zipfile.ZipFile(OFFICIAL) as archive, zipfile.ZipFile(PARENT_ARCHIVE) as parent:
        official_members = {}
        official_directories = []
        for item in archive.infolist():
            path = official_member_path(item)
            require(path.parts and path.parts[0] == "participant", "Unexpected official root")
            require(not stat.S_ISLNK(item.external_attr >> 16), "Official archive has a symlink")
            if item.is_dir():
                official_directories.append(path)
                continue
            name = path.as_posix()
            require(name not in official_members, "Duplicate official member")
            official_members[name] = item
            official_hashes[name] = hashlib.sha256(archive.read(item)).hexdigest()

        expected_overlay = {
            item.filename.removeprefix("version/participant/"): item
            for item in parent.infolist()
            if item.filename.startswith("version/participant/") and not item.is_dir()
            and not cache_file(PurePosixPath(item.filename))
        }
        actual_overlay = {path.relative_to(OVERLAY).as_posix(): path
                          for path in OVERLAY.rglob("*")
                          if path.is_file() and not cache_file(path)}
        require(set(actual_overlay) == set(expected_overlay),
                "Frozen overlay file set differs from its fixed archive")
        for name, source in actual_overlay.items():
            safe_relative(name)
            require(not source.is_symlink(), "Overlay contains a symlink")
            digest = sha(source)
            require(digest == hashlib.sha256(parent.read(expected_overlay[name])).hexdigest(),
                    f"Overlay bytes differ from frozen archive: {name}")
            target_name = "participant/" + name
            if target_name in official_hashes:
                require(digest == official_hashes[target_name],
                        f"Overlay would change an official file: {target_name}")
                same_byte_overlays.append(target_name)

        for task in ("pingpang", "basketball"):
            alias = ALIASES / task / "participant/release_main_v001.py"
            require(alias.is_file(), f"Missing explicit alias: {alias}")
            name = f"participant/{task}/participant/release_main_v001.py"
            require(name not in official_hashes and name.removeprefix("participant/")
                    not in actual_overlay, f"Alias would overwrite an existing file: {name}")

        # All source checks happen before the first output write. Any later
        # failure leaves the partially materialized tree intact for diagnosis.
        BUNDLE.mkdir(parents=True, exist_ok=False)
        for directory in official_directories:
            (BUNDLE / directory).mkdir(parents=True, exist_ok=True)
        for name, item in official_members.items():
            target = BUNDLE / safe_relative(name)
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(item) as source, target.open("xb") as destination:
                shutil.copyfileobj(source, destination)
            mode = (item.external_attr >> 16) & 0o777
            if mode and os.name != "nt":
                target.chmod(mode)
            sources[name] = f"participant.zip!{name}"
        for name, source in actual_overlay.items():
            target_name = "participant/" + name
            target = BUNDLE / safe_relative(target_name)
            if target.exists():
                require(sha(target) == sha(source), f"Official overlap changed: {target_name}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            sources[target_name] = relative(source)
        for task in ("pingpang", "basketball"):
            source = ALIASES / task / "participant/release_main_v001.py"
            name = f"participant/{task}/participant/release_main_v001.py"
            shutil.copyfile(source, BUNDLE / name)
            sources[name] = relative(source)

    for name, expected in official_hashes.items():
        require(sha(BUNDLE / name) == expected, f"Official bytes changed after assembly: {name}")
    learned = []
    for name, expected in LEARNED.items():
        path = BUNDLE / "participant/pingpang/participant/weights" / name
        actual = sha(path)
        require(actual == expected, f"Learning asset identity changed: {name}")
        learned.append(dict(path=path.relative_to(BUNDLE).as_posix(), sha256=actual,
                            bytes=path.stat().st_size, training_scope="development121"))

    public_paths = {task: check_public_paths(BUNDLE / "participant" / task)
                    for task in ("pingpang", "basketball")}
    checks = {}
    for task in ("pingpang", "basketball"):
        task_root = BUNDLE / "participant" / task
        expected_module = ("participant.table_guard_v001.masked_solution"
                           if task == "pingpang" else "participant.solution")
        program = ("import importlib; "
                   "a=importlib.import_module('participant.release_main_v001'); "
                   f"b=importlib.import_module('{expected_module}'); "
                   "assert a.Solution is b.Solution; "
                   "print('same_class_identity=True; no prepare or inference called')")
        checks[task] = dict(integrity=execute_check(task_root, ["integrity.py", "--verify"]),
                            alias_identity=execute_check(task_root, ["-c", program]))

    files = [dict(path=name, bytes=(BUNDLE / name).stat().st_size,
                  sha256=sha(BUNDLE / name), source=sources[name]) for name in sorted(sources)]
    manifest = dict(
        schema="frozen_main_release_runtime.v1", created_at_utc=datetime.now(timezone.utc).isoformat(),
        candidate="MASKED_TABLE_V001", entrypoint=ENTRYPOINT,
        advertised_entrypoints=[ENTRYPOINT],
        entrypoint_scope="Only the common main alias is declared; retained research files are not advertised.",
        tasks=dict(pingpang="participant.table_guard_v001.masked_solution:Solution",
                   basketball="participant.solution:Solution"),
        default_entrypoints_changed=False, official_submission=False,
        official_archive=dict(path=relative(OFFICIAL), sha256=OFFICIAL_SHA),
        official_filename_policy="For members without ZIP UTF-8 flag, recover raw CP437 bytes and strictly decode UTF-8; content bytes are unchanged.",
        frozen_overlay_archive=dict(path=relative(PARENT_ARCHIVE), sha256=PARENT_SHA),
        official_files_unchanged=True, official_file_count=len(official_hashes),
        identical_official_overlay_files=sorted(same_byte_overlays),
        frozen_overlay_file_count=len(actual_overlay), learned_assets=learned,
        file_scope="Every regular file under bundle/participant; this manifest is outside that scope.",
        public_manifest_paths=public_paths, files=files)
    write_new_json(BUNDLE / "runtime_manifest.json", manifest)
    checks_passed = all(result["exit_code"] == 0 for task in checks.values() for result in task.values())
    paths_passed = all(result["all_resolvable"] for result in public_paths.values())
    receipt = dict(schema="main_release_preparation.v1", started_at_utc=started,
        finished_at_utc=datetime.now(timezone.utc).isoformat(),
        bundle=relative(BUNDLE), runtime_manifest_sha256=sha(BUNDLE / "runtime_manifest.json"),
        materialized=True, files=len(files), bytes=sum(row["bytes"] for row in files),
        official_files_unchanged=True, learned_assets_verified=len(learned),
        public_manifest_paths=public_paths, checks=checks,
        checks_passed=checks_passed, public_paths_passed=paths_passed,
        no_inference=True, no_training=True, no_ssh=True, protected33_used=False,
        archive_created=False, complete_runtime_acceptance=False)
    write_new_json(RECEIPT, receipt)
    print(json.dumps(dict(bundle=relative(BUNDLE), receipt=relative(RECEIPT),
        files=len(files), checks_passed=checks_passed, public_paths_passed=paths_passed,
        archive_created=False), ensure_ascii=False))
    return 0 if checks_passed and paths_passed else 2


if __name__ == "__main__":
    raise SystemExit(main())
