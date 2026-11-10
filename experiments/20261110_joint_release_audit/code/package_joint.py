"""Prepare the fixed CHANNEL154 + C01 local package; never prepare models or run videos."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path, PurePosixPath
import shutil
import zipfile


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
SOURCE = EXP / 'runs/source_bfcc79f/extracted'
ASSETS = EXP / 'runs/basketball_assets_v001'
COMMIT = 'bfcc79f242d31af899a4cd03f208a68eb4a6e039'
MANIFEST = SOURCE / 'experiments/20261108_basketball_tracklet_refine/analysis/delivery_v2/verification.json'
MANIFEST_SHA = 'f346ba8fee0deb4661ca60d14257f571448aa7f3449b2b16e67277fc6bedd6b7'
BASE = ROOT / 'experiments/20261109_final154_refit/runs/channel154_platform_stage_v001/channel_table154_platform_stage_v001.zip'
BASE_SHA = '229464d66d20260aa8f0a4d7e8d924229e99fe8e6cc7695385f53efe47bdb2a4'
HELPER = ROOT / 'experiments/20261109_final154_refit/code/package_channel154.py'
HELPER_SHA = '37a4d6c2d0b7094e6efcc869f8ef7fe6509018bc01e8359cbc51b40ce2964e83'
DEFAULT = 'participant/basketball/participant/solution.py'
REFERENCE = 'participant/basketball/participant/official_reference.py'
PATCH = 'participant/basketball/participant/bb_tracker_ablation_v1/solution.py'
OLD_IMPORT = b'from ..solution import Solution as OfficialSolution'
NEW_IMPORT = b'from ..official_reference import Solution as OfficialSolution'
SHIM = b'"""Joint delivery: frozen basketball GAP3+C01 candidate."""\nfrom .bb_cluster_link_v1.solution import Solution\n'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def helper():
    if digest(HELPER.read_bytes()) != HELPER_SHA:
        raise ValueError('Verified packaging helper changed')
    spec = importlib.util.spec_from_file_location('channel_package_helpers', HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def package(output):
    api = helper()
    output = output.resolve()
    api.require(output.is_relative_to(EXP / 'runs') and not output.exists(), 'Use a new joint runs directory')
    api.require(api.sha(BASE) == BASE_SHA and api.sha(MANIFEST) == MANIFEST_SHA, 'Frozen input identity changed')
    manifest = api.read(MANIFEST)['manifest']
    rows = manifest['files']
    api.require(len(rows) == len({row['path'] for row in rows}) == 43, 'Expected the 43 basketball delivery assets')
    additions, source_receipts = {}, []
    for row in rows:
        name = row['path']
        posix = PurePosixPath(name)
        api.require(not posix.is_absolute() and '..' not in posix.parts and
                    (name.startswith('participant/basketball/participant/') or
                     name == 'licenses/LICENSE_ULTRALYTICS_AGPL3'), 'Unexpected basketball asset path')
        source = SOURCE / name
        if not source.is_file():
            source = ASSETS / name
        data = source.read_bytes()
        api.require(len(data) == row['bytes'] and digest(data) == row['sha256'], 'Basketball asset changed: ' + name)
        additions[name] = data
        source_receipts.append(dict(row, source=source.relative_to(ROOT).as_posix()))
    api.require(additions[PATCH].count(OLD_IMPORT) == 1, 'Expected exactly one official-parent import')
    additions[PATCH] = additions[PATCH].replace(OLD_IMPORT, NEW_IMPORT)
    old_hashes, hashes = {}, {}
    output.mkdir(parents=True)
    archive_path = output / 'channel154_basketball_c01_joint_v001.zip'
    with zipfile.ZipFile(BASE) as base, zipfile.ZipFile(archive_path, 'x', zipfile.ZIP_DEFLATED) as target:
        names = base.namelist()
        api.require(len(names) == len(set(names)) == 217 and REFERENCE not in names, 'Unexpected CHANNEL154 archive layout')
        original_default = base.read(DEFAULT)
        api.require(digest(original_default) == manifest['expected_framework_hashes'][DEFAULT],
                    'Basketball reference is not the frozen official solution')
        additions[REFERENCE] = original_default
        for name, expected in manifest['expected_framework_hashes'].items():
            if name.startswith('participant/basketball/'):
                api.require(digest(base.read(name)) == expected, 'Basketball official base differs: ' + name)
        for info in base.infolist():
            name = info.filename
            posix = PurePosixPath(name)
            api.require(not posix.is_absolute() and '..' not in posix.parts and posix.parts[0] == 'participant',
                        'Unexpected base member path')
            with base.open(info) as stream:
                old_hashes[name] = api.stream_sha(stream)
            if name == DEFAULT:
                target.writestr(copy.copy(info), SHIM)
            elif name in additions:
                api.require(digest(additions[name]) == old_hashes[name], 'Unexpected existing basketball member conflict: ' + name)
                target.writestr(copy.copy(info), additions[name])
            else:
                with base.open(info) as incoming, target.open(copy.copy(info), 'w') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
        for name in sorted(set(additions) - set(names)):
            target.writestr(name, additions[name])
    with zipfile.ZipFile(archive_path) as archive:
        expected_names = set(names) | set(additions)
        api.require(len(archive.namelist()) == len(expected_names) and set(archive.namelist()) == expected_names
                    and archive.testzip() is None, 'Joint membership or CRC failed')
        for name in archive.namelist():
            with archive.open(name) as stream:
                hashes[name] = api.stream_sha(stream)
        api.require({name for name in names if hashes[name] != old_hashes[name]} == {DEFAULT},
                    'Existing files changed beyond basketball default')
        api.require(all(hashes[name] == digest(data) for name, data in additions.items()), 'Packaged basketball assets differ')
        archive.extractall(output)
    api.require(all(api.sha(output / name) == value for name, value in hashes.items()), 'Unpacked bytes differ')
    basketball_root = output / 'participant/basketball'
    programs = {
        'default_first': "import participant.solution as d; from participant.bb_cluster_link_v1.solution import Solution as C; from participant.bb_tracklet_link_v1.solution import Solution as L; from participant.official_reference import Solution as O; assert d.Solution is C and issubclass(C,L) and issubclass(L,O); print('default, C01 and D1_L2 parent chain verified')",
        'explicit_first': "from participant.bb_cluster_link_v1.solution import Solution as C; import participant.solution as d; assert C is d.Solution; print('explicit-first import verified')",
        'fallback_first': "from participant.bb_tracklet_link_v1.solution import Solution as L; from participant.bb_cluster_link_v1.solution import Solution as C; import participant.solution as d; assert issubclass(C,L) and C is d.Solution; print('D1_L2 explicit fallback import verified')",
    }
    checks = {'pingpang_integrity': api.check(output / 'participant/pingpang', ['integrity.py', '--verify']),
              'basketball_integrity': api.check(basketball_root, ['integrity.py', '--verify']),
              'pingpang_default': api.check(output / 'participant/pingpang', ['-c',
                  'import participant.solution as d; from participant.table_guard_v001.channel_solution import Solution as C; assert d.Solution is C'])}
    checks.update({name: api.check(basketball_root, ['-c', program]) for name, program in programs.items()})
    passed = all(row['exit_code'] == 0 for row in checks.values())
    pingpang = {name: value for name, value in old_hashes.items() if name.startswith('participant/pingpang/')}
    receipt = dict(schema='joint_channel154_c01_package.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        source_commit=COMMIT, manifest_sha256=MANIFEST_SHA, base_archive_sha256=BASE_SHA,
        script_sha256=api.sha(Path(__file__)), helper_sha256=HELPER_SHA,
        archive=archive_path.name, bytes=archive_path.stat().st_size, sha256=api.sha(archive_path),
        members=len(hashes), crc_ok=True, source_basketball_assets=source_receipts,
        added_members=sorted(set(hashes) - set(names)), base_changed_members=[DEFAULT],
        runtime_source_patch=dict(path=PATCH, old_import=OLD_IMPORT.decode(), new_import=NEW_IMPORT.decode(),
                                  before_sha256=next(row['sha256'] for row in rows if row['path'] == PATCH), after_sha256=hashes[PATCH]),
        original_reference=dict(path=REFERENCE, sha256=hashes[REFERENCE], original_path=DEFAULT),
        pingpang_members_unchanged=len(pingpang), pingpang_unchanged=True,
        pingpang_manifest_sha256=digest(json.dumps(pingpang, sort_keys=True, separators=(',', ':')).encode()),
        framework_and_public_data_unchanged=True, extraction_hashes_verified=True,
        checks=checks, local_package_passed=passed, model_prepare_or_inference_called=False,
        server_connected=False, target_joint_selftest_done=False, submitted=False)
    (output / 'package_check.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    api.require(passed, 'Package retained; inspect the failed local import or integrity check')
    shareable = sorted(name for name in additions if '/weights/' not in name)
    merge = dict(schema='joint_basketball_source_merge.v1', source_commit=COMMIT,
        original_basketball_default_preserved_in_shared_tree=True, package_default_is_separate=True,
        no_shared_tree_writes_performed=True, weights_not_for_git=True,
        files=[dict(source=(output / name).relative_to(ROOT).as_posix(), destination=name,
                    sha256=hashes[name], bytes=(output / name).stat().st_size,
                    role=('official_reference_copy' if name == REFERENCE else
                          'one_line_parent_import_patch' if name == PATCH else 'frozen_basketball_delivery_asset'))
               for name in shareable])
    api.require(len(shareable) == 42 and DEFAULT not in shareable, 'Unexpected shareable source mapping')
    (output / 'merge_sources_v001.json').write_text(json.dumps(merge, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: receipt[key] for key in ('archive', 'bytes', 'sha256', 'members', 'pingpang_members_unchanged', 'local_package_passed')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP / 'runs/joint_package_v001')
    package(parser.parse_args().output)
