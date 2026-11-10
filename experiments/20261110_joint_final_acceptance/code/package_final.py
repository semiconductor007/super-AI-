"""Add the accepted visual154 overlay to the previously audited joint package."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / 'experiments/20261110_joint_release_audit/runs/joint_package_v001/channel154_basketball_c01_joint_v001.zip'
VISUAL = ROOT / 'experiments/20261110_visual_calibration/runs/release_v001/visual_calibrated154_overlay_v001.zip'
OLD_SHA = '3289bdd582fcb614a66cc58f6c2b460cf0c01317b64efbf93bd65a2de2b77ca8'
VISUAL_SHA = 'c6572642613feba869df84cce1cc8bbc0b5a3586f4c270aee53ca201bb4a1d52'
DEFAULT = 'participant/pingpang/participant/solution.py'
SHIM = b'"""Final joint delivery: calibrated visual evidence over CHANNEL154."""\nfrom .visual_calibration_v001.solution import Solution\n'
LICENSE = 'participant/basketball/participant/licenses/LICENSE_ULTRALYTICS_AGPL3'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for data in iter(lambda: stream.read(1048576), b''):
            h.update(data)
    return h.hexdigest()


def write(path, value):
    with path.open('w', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def package(output):
    assert sha(OLD) == OLD_SHA and sha(VISUAL) == VISUAL_SHA
    assert output.is_relative_to(EXP / 'runs') and not output.exists()
    output.mkdir(parents=True)
    hashes, sizes, original = {}, {}, {}
    archive_path = output / 'visual154_basketball_c01_joint_v002.zip'
    with zipfile.ZipFile(OLD) as old, zipfile.ZipFile(VISUAL) as visual:
        release = json.loads(visual.read('release_manifest.json'))
        additions = {'participant/' + r['path']: visual.read(r['path']) for r in release['files']}
        assert all(hashlib.sha256(additions['participant/' + r['path']]).hexdigest() == r['sha256'] for r in release['files'])
        assert not (set(additions) & set(old.namelist()))
        additions[LICENSE] = old.read('licenses/LICENSE_ULTRALYTICS_AGPL3')
        additions[DEFAULT] = SHIM
        with zipfile.ZipFile(archive_path, 'x', zipfile.ZIP_DEFLATED) as target:
            for name in sorted(set(old.namelist()) | set(additions)):
                assert '..' not in Path(name).parts and not name.startswith('/')
                if name in old.namelist():
                    original[name] = hashlib.sha256(old.read(name)).hexdigest()
                data = additions[name] if name in additions else old.read(name)
                hashes[name], sizes[name] = hashlib.sha256(data).hexdigest(), len(data)
                target.writestr(name, data)
    with zipfile.ZipFile(archive_path) as packed:
        assert packed.testzip() is None and set(packed.namelist()) == set(hashes)
        for name, digest in hashes.items():
            assert hashlib.sha256(packed.read(name)).hexdigest() == digest
        packed.extractall(output)
    assert {n for n in original if hashes[n] != original[n]} == {DEFAULT}
    spec = importlib.util.spec_from_file_location('existing_package_checks', ROOT / 'experiments/20261109_final154_refit/code/package_channel154.py')
    api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(api)
    checks = {task + '_integrity': api.check(output / 'participant' / task, ['integrity.py', '--verify'])
              for task in ('pingpang', 'basketball')}
    checks['pingpang_default'] = api.check(output / 'participant/pingpang', ['-c',
        'import participant.solution as d; from participant.visual_calibration_v001.solution import Solution as V; assert d.Solution is V'])
    checks['basketball_default_and_fallback'] = api.check(output / 'participant/basketball', ['-c',
        'import participant.solution as d; from participant.bb_cluster_link_v1.solution import Solution as C; from participant.bb_tracklet_link_v1.solution import Solution as L; assert d.Solution is C and issubclass(C,L)'])
    manifest = dict(schema='joint_visual154_c01.v1', pingpang='VISUAL_CALIBRATED_SCALE_AWARE_FINAL154_V001',
        basketball='D1_L2_GAP3_C01', basketball_commit='bfcc79f242d31af899a4cd03f208a68eb4a6e039',
        base_sha256=OLD_SHA, visual_overlay_sha256=VISUAL_SHA, deployment_seal=release['deployment_seal'],
        files=[dict(path=n, bytes=sizes[n], sha256=h) for n,h in sorted(hashes.items())],
        changed_original_members=[DEFAULT], added_members=sorted(set(hashes)-set(original)),
        archive=archive_path.name, archive_bytes=archive_path.stat().st_size, archive_sha256=sha(archive_path),
        checks=checks, local_passed=all(r['exit_code'] == 0 for r in checks.values()),
        server_uploaded=False, joint_video_tested=False, captain_deployed=False, platform_submitted=False)
    write(output / 'manifest.json', manifest)
    assert manifest['local_passed'], 'Inspect local check receipt; no video inference was attempted'
    print(json.dumps({k:manifest[k] for k in ('archive','archive_bytes','archive_sha256','local_passed')}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP / 'runs/joint_package_v002')
    package(parser.parse_args().output.resolve())
