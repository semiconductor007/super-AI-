"""Preserve passed B0, activate verified candidate at real /participant, self-test.

No instance power operation, platform image upload or competition submission.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

EXP = Path('/mnt/storage/experiments/20261017_fps_compatibility_fix')
OUT = EXP / 'runs/default_joint_v001'
PACKAGE = Path('/opt/gap_v002_fps_compat_v001_20261017')
ACTIVE = Path('/participant')
STAGE = Path('/participant_fps_compat_stage_v001')
BACKUP = Path('/opt/official_original_before_fps_compat_v001')
PY = '/opt/conda/envs/conda_env/bin/python3'


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert json.loads((EXP / 'runs/full_v001/run_status.json').read_text())['status'] == 'ok'
    OUT.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', started_at=now(), pid=os.getpid(), completed=[], active_root_switched=False)
    env = os.environ.copy()
    env.pop('SOLUTION', None)
    env.pop('DECODER', None)
    env['PATH'] = '/opt/conda/envs/conda_env/bin:' + env.get('PATH', '/usr/bin:/bin')
    torch_lib = '/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'
    env['LD_LIBRARY_PATH'] = torch_lib + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')

    def verify(project):
        files = json.loads((PACKAGE / 'PACKAGE_MANIFEST.json').read_text())['files']
        count = 0
        for relative, identity in files.items():
            if not relative.startswith('participant/'):
                continue
            p = project / Path(relative).relative_to('participant')
            assert p.is_file() and not p.is_symlink(), relative
            assert digest(p) == identity['sha256'] and p.stat().st_size == identity['bytes'], relative
            count += 1
        return count

    def run(name, command):
        dump(OUT / (name + '_command.json'), dict(command=command, cwd='/participant', solution_override=None))
        with (OUT / (name + '.log')).open('x') as log:
            child = subprocess.Popen(command, cwd=ACTIVE, env=env, stdout=log, stderr=subprocess.STDOUT)
            state.update(stage=name, active_pid=child.pid)
            dump(OUT / 'run_status.json', state)
            rc = child.wait()
        (OUT / (name + '.exit_code.txt')).write_text(str(rc) + '\n')
        assert rc == 0, (name, rc)
        state['completed'].append(name)
        state['active_pid'] = None
        dump(OUT / 'run_status.json', state)

    try:
        assert ACTIVE.is_dir() and not ACTIVE.is_symlink()
        assert digest(ACTIVE / 'pingpang/participant/solution.py') == '98ea900788f70f8cbbe5e3f115cfd1d2850887d3c36511682c75315517236350'
        assert not STAGE.exists() and not BACKUP.exists()
        shutil.copytree(PACKAGE / 'participant', STAGE, ignore=shutil.ignore_patterns('__pycache__'))
        inputs = STAGE / 'input'
        assert not inputs.exists()
        inputs.mkdir()
        data = {}
        for task in ('pingpang', 'basketball'):
            source = (ACTIVE / 'input' / task).resolve(strict=True)
            manifest = json.loads((source / 'manifest.json').read_text())
            shutil.copytree(source, inputs / task)
            for p in source.rglob('*'):
                if p.is_file():
                    assert digest(p) == digest(inputs / task / p.relative_to(source))
            data[task] = dict(source=str(source), copied_videos=len(manifest['videos']))
        count = verify(STAGE)
        os.rename(ACTIVE, BACKUP)
        try:
            os.rename(STAGE, ACTIVE)
        except BaseException:
            os.rename(BACKUP, ACTIVE)
            raise
        state['active_root_switched'] = True
        dump(OUT / 'activation_receipt.json', dict(activated_at=now(), source_package=str(PACKAGE),
            preserved_passed_official_root=str(BACKUP), participant_is_symlink=ACTIVE.is_symlink(),
            verified_candidate_runtime_files=count, actual_default_sha256=digest(ACTIVE / 'pingpang/participant/solution.py'),
            original_input_bytes_preserved=True, input_datasets=data, platform_upload=False, official_submission=False))
        assert verify(ACTIVE) == count
        for task in ('pingpang', 'basketball'):
            run(task + '_integrity', [PY, str(ACTIVE / task / 'integrity.py'), '--verify'])
            run(task + '_environment', [PY, str(ACTIVE / task / 'scripts/check_env.py')])
        run('joint', ['/participant/run_all.sh', 'input', str(OUT / 'joint')])
        for task in ('pingpang', 'basketball'):
            run(task + '_solution', [PY, str(ACTIVE / task / 'scripts/check_solution.py'),
                                    '--input', '/participant/input/' + task,
                                    '--solution', 'participant.solution:Solution'])
            quick = ACTIVE / task / 'scripts/out_check_solution'
            if quick.is_dir():
                shutil.copytree(quick, OUT / (task + '_quick_output'))
        actual = {}
        for task in ('pingpang', 'basketball'):
            path = OUT / 'joint' / task
            s = json.loads((path / 'run_status.json').read_text())
            assert s['status'] == 'ok' and not s['validation']['n_errors']
            assert all(r['status'] == 'ok' for r in s['videos'])
            actual[task] = dict(performance=s['performance'], validation=s['validation'],
                                videos=len(s['videos']), predictions_sha256=digest(path / 'predictions.jsonl'))
        before = (EXP / 'runs/full_v001/candidate_A/predictions.jsonl').read_text().splitlines()
        after = (OUT / 'joint/pingpang/predictions.jsonl').read_text().splitlines()
        assert [json.loads(x) for x in before] == [json.loads(x) for x in after], 'Inspect actual default output mismatch'
        dump(OUT / 'verification.json', dict(checked_at=now(), official_joint_exit=0, tasks=actual,
            actual_default_matches_explicit_candidate=True, registered_files_still_verified=verify(ACTIVE),
            platform_upload=False, official_submission=False, hidden_score=None))
        state.update(status='ok', exit_code=0)
    except BaseException as ex:
        state.update(status='failed', exit_code=1, error=repr(ex))
        raise
    finally:
        state['finished_at'] = now()
        dump(OUT / 'run_status.json', state)
        (OUT / 'exit_code.txt').write_text(str(state['exit_code']) + '\n')


if __name__ == '__main__':
    main()
