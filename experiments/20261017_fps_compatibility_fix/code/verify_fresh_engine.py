"""Resolve the extra cross-engine comparison using the actual newly built engine.

Preserves any initial comparison failure and all official stage outcomes.
"""
import datetime
import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

EXP = Path('/mnt/storage/experiments/20261017_fps_compatibility_fix')
OUT = EXP / 'runs/new_engine_control_v001'


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    previous = EXP / 'runs/default_joint_v001'
    first = json.loads((previous / 'run_status.json').read_text())
    assert len(first['completed']) == 7 and first['active_pid'] is None
    assert first['status'] in ('ok', 'failed')
    if first['status'] == 'failed':
        assert 'Inspect actual default output mismatch' in first['error'], first
    for task in ('pingpang', 'basketball'):
        s = json.loads((previous / 'joint' / task / 'run_status.json').read_text())
        assert s['status'] == 'ok' and not s['validation']['n_errors']
        assert all(v['status'] == 'ok' for v in s['videos'])
    OUT.mkdir(exist_ok=False)
    state = dict(status='running', pid=os.getpid(), started_at=now())
    dump(OUT / 'run_status.json', state)
    try:
        old = Path('/opt/gap_v002_20261016/participant_before_official_diag_v001')
        shutil.copytree(previous / 'joint/pingpang/trt_cache', OUT / 'parent/trt_cache')
        env = os.environ.copy()
        env.pop('SOLUTION', None)
        env.pop('DECODER', None)
        env['PATH'] = '/opt/conda/envs/conda_env/bin:' + env.get('PATH', '/usr/bin:/bin')
        env['PYTHONPATH'] = str(old / 'pingpang')
        torch_lib = '/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'
        env['LD_LIBRARY_PATH'] = torch_lib + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
        command = ['/opt/conda/envs/conda_env/bin/python3', str(old / 'pingpang/run.py'),
                   '--input', '/participant/input/pingpang', '--output', str(OUT / 'parent'),
                   '--solution', 'participant.solution:Solution', '--decoder', 'gpu']
        dump(OUT / 'parent_command.json', dict(command=command, cwd='/participant', purpose='Unmodified V002 with newly built joint engine'))
        with (OUT / 'parent.log').open('x') as log:
            child = subprocess.Popen(command, cwd='/participant', env=env, stdout=log, stderr=subprocess.STDOUT)
            state['active_pid'] = child.pid
            dump(OUT / 'run_status.json', state)
            rc = child.wait()
        (OUT / 'parent.exit_code.txt').write_text(str(rc) + '\n')
        assert rc == 0
        parent_status = json.loads((OUT / 'parent/run_status.json').read_text())
        assert parent_status['status'] == 'ok' and not parent_status['validation']['n_errors']
        actual = previous / 'joint/pingpang/predictions.jsonl'
        control = OUT / 'parent/predictions.jsonl'
        cached = EXP / 'runs/full_v001/candidate_A/predictions.jsonl'
        equal = rows(actual) == rows(control)
        engines = {}
        for name, base in [('old_cached', EXP / 'runs/full_v001/candidate_A/trt_cache'),
                           ('new_joint', previous / 'joint/pingpang/trt_cache'),
                           ('control', OUT / 'parent/trt_cache')]:
            engines[name] = {p.relative_to(base).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                             for p in base.rglob('*.engine')}
        dump(OUT / 'comparison.json', dict(checked_at=now(), actual_default_equals_parent_same_new_engine=equal,
            initial_cached_vs_fresh_equal=rows(cached) == rows(actual), engine_sha256=engines,
            same_new_engine_bytes=engines['new_joint'] == engines['control'],
            original_cross_engine_guard_status=first['status'],
            parent_performance=parent_status['performance'], official_submission=False,
            explanation='Cross-engine numeric or event differences are distinct from the one-line admission fix; only claim equivalence after controlled comparison'))
        assert engines['new_joint'] == engines['control'] and equal
        state.update(status='ok', exit_code=0)
    except BaseException as ex:
        state.update(status='failed', exit_code=1, error=repr(ex))
        raise
    finally:
        state.update(finished_at=now(), active_pid=None)
        dump(OUT / 'run_status.json', state)
        (OUT / 'exit_code.txt').write_text(str(state['exit_code']) + '\n')


if __name__ == '__main__':
    main()
