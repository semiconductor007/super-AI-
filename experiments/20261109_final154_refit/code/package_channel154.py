"""Clone the accepted CHANNEL platform archive with its five evaluated154 assets."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import zipfile


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
BASE = EXP.parent / '20261109_visual_external_gate/runs/channel_stage_v001/channel_table_platform_stage_v001.zip'
BASE_SHA = 'ac193629c019237544133081c83ad5093ac66b0ffaca5338c22350d69cff316b'
BUNDLE = EXP / 'runs/evaluation_packet_v002/bundle'
SCORE = EXP / 'runs/scores_v001/summary.json'
SCORE_SHA = 'f0ffe39e25621c00a725ea05fdb962bef7c393be07c7a28f5ab2f0f2b338295d'
PLAN_SHA = 'd3d6cecfa887d46bfed92e9ff47b80984895244928375d4c85d698b52bd2a476'
WEIGHTS = dict(dense='channel_adaptation_v001/dense/model.pt',
               window='channel_adaptation_v001/window/model.pt',
               gap='masked_gap_v001/model.json', table='table_guard_v001/model_final.pth',
               table_metadata='table_guard_v001/metadata.json')
NORMALIZATION = {'dense': 'ee3e9ba002b8a36add4f4e8988f1fda2d00b2e36a88d6e5b878a5b31bc8c0fa8',
                 'window': '418059c84f9d534fa707656e033ce220be52d1242895e814009cb7903a1b2b6e'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stream_sha(stream):
    digest = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b''):
        digest.update(block)
    return digest.hexdigest()


def sha(path):
    with Path(path).open('rb') as stream:
        return stream_sha(stream)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def check(task_root, arguments):
    environment = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
    command = [sys.executable, '-B', *arguments]
    process = subprocess.run(command, cwd=task_root, env=environment, capture_output=True,
                             text=True, encoding='utf-8', errors='replace', timeout=90)
    return dict(command=command, cwd=task_root.relative_to(ROOT).as_posix(),
                exit_code=process.returncode, stdout=process.stdout, stderr=process.stderr)


def package(output):
    output = output.resolve()
    require(output.is_relative_to(EXP / 'runs') and not output.exists(), 'Use a new final154 runs directory')
    require(sha(BASE) == BASE_SHA and sha(SCORE) == SCORE_SHA and sha(BUNDLE / 'final_plan.json') == PLAN_SHA,
            'Frozen base archive, score, or final asset plan changed')
    score, plan = read(SCORE), read(BUNDLE / 'final_plan.json')
    require(score['chain'] == plan['chain'] == 'CHANNEL_TABLE' and score['final154_gate_pass'] is True
            and score['final_weight_sha256'] == plan['weight_sha256']
            and set(plan['weight_sha256']) == set(WEIGHTS), 'Only the accepted same-graph154 assets can be packaged')
    replacements = {}
    for key, name in WEIGHTS.items():
        relative = 'pingpang/participant/weights/' + name
        source = BUNDLE / 'overlay' / relative
        require(sha(source) == plan['weight_sha256'][key], 'Evaluated overlay asset changed: ' + key)
        replacements['participant/' + relative] = source
    metadata = read(replacements['participant/pingpang/participant/weights/table_guard_v001/metadata.json'])
    require(metadata['weights_sha256'] == plan['weight_sha256']['table'], 'Table metadata does not identify the fitted model')

    archive_path = output / 'channel_table154_platform_stage_v001.zip'
    old_hashes, new_hashes = {}, {}
    output.mkdir(parents=True)
    with zipfile.ZipFile(BASE) as source, zipfile.ZipFile(archive_path, 'x') as target:
        names = source.namelist()
        require(len(names) == len(set(names)) == 217 and set(replacements) <= set(names), 'Unexpected base archive membership')
        for info in source.infolist():
            path = PurePosixPath(info.filename)
            require(path.parts[0] == 'participant' and '..' not in path.parts and not path.is_absolute(),
                    'Unexpected archive member path')
            with source.open(info) as stream:
                old_hashes[info.filename] = stream_sha(stream)
            if info.filename in replacements:
                target.writestr(copy.copy(info), replacements[info.filename].read_bytes())
            else:
                with source.open(info) as incoming, target.open(copy.copy(info), 'w') as outgoing:
                    shutil.copyfileobj(incoming, outgoing, length=1024 * 1024)
    with zipfile.ZipFile(archive_path) as archive:
        require(archive.namelist() == names and archive.testzip() is None, 'Archive membership or CRC differs')
        for name in names:
            with archive.open(name) as stream:
                new_hashes[name] = stream_sha(stream)
        changed = {name for name in names if old_hashes[name] != new_hashes[name]}
        require(changed == set(replacements), 'Changes exceed or omit the five accepted assets')
        require(all(new_hashes[name] == sha(path) for name, path in replacements.items()), 'Packaged asset SHA differs')
        for kind, expected in NORMALIZATION.items():
            name = f'participant/pingpang/participant/weights/channel_adaptation_v001/{kind}/normalization.json'
            require(new_hashes[name] == old_hashes[name] == expected, 'Frozen normalization changed')
        archive.extractall(output)
    require(all(sha(output / name) == digest for name, digest in new_hashes.items()), 'Extracted runtime differs from ZIP')

    checks = {}
    for task in ('pingpang', 'basketball'):
        task_root = output / 'participant' / task
        program = ('import participant.solution as current; '
                   'from participant.table_guard_v001.channel_solution import Solution; '
                   "assert current.Solution is Solution; print('CHANNEL_TABLE default class identity verified')"
                   if task == 'pingpang' else
                   "import participant.solution as current; assert current.Solution.__module__ == 'participant.solution'; "
                   "print('Official basketball default class imported')")
        checks[task] = dict(integrity=check(task_root, ['integrity.py', '--verify']),
                            default_import=check(task_root, ['-c', program]))
    passed = all(result['exit_code'] == 0 for task in checks.values() for result in task.values())
    unchanged = {name: digest for name, digest in new_hashes.items() if name not in replacements}
    receipt = dict(schema='channel154_platform_package.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        archive=archive_path.name, bytes=archive_path.stat().st_size, sha256=sha(archive_path),
        script_sha256=sha(Path(__file__)), base_archive=BASE.relative_to(ROOT).as_posix(), base_sha256=BASE_SHA,
        fixed_score_sha256=SCORE_SHA, final_plan_sha256=PLAN_SHA,
        members=217, crc_ok=True, unchanged_members=len(unchanged),
        unchanged_members_manifest_sha256=hashlib.sha256(json.dumps(unchanged, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
        replacements=[dict(path=name, source=path.relative_to(ROOT).as_posix(), before_sha256=old_hashes[name],
                           sha256=new_hashes[name]) for name, path in sorted(replacements.items())],
        normalization_sha256=NORMALIZATION, default_entrypoints_unchanged=True, official_framework_unchanged=True,
        basketball_original_unchanged=True, public_data_unchanged=True, extraction_hashes_verified=True,
        checks=checks, local_package_passed=passed, model_prepare_or_inference_called=False,
        platform_tested_this154_package=False, captain_instance_modified=False, submitted=False,
        remaining='Merge the final teammate basketball version, then perform target-platform joint self-test before submission.')
    (output / 'package_check.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    require(passed, 'Package preserved; inspect package_check.json for the failed local check')
    print(json.dumps({key: receipt[key] for key in ('archive', 'bytes', 'sha256', 'members', 'unchanged_members',
                                                  'local_package_passed')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP / 'runs/channel154_platform_stage_v001')
    package(parser.parse_args().output)
