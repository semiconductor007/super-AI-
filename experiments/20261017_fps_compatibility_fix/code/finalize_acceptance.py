"""Wait for official validation, run needed engine control, then seal evidence."""
import datetime
import json
import os
import subprocess
import time
from pathlib import Path

EXP = Path('/mnt/storage/experiments/20261017_fps_compatibility_fix')
OUT = EXP / 'runs/finalization_v001'


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    OUT.mkdir(exist_ok=False)
    state = dict(status='running', pid=os.getpid(), started_at=now(), stage='waiting_official_validation', completed=[])
    dump(OUT / 'run_status.json', state)

    def run(name):
        command = ['/opt/conda/envs/conda_env/bin/python3', '-u', str(EXP / 'code' / (name + '.py'))]
        dump(OUT / (name + '_command.json'), dict(command=command))
        with (OUT / (name + '.log')).open('x') as log:
            child = subprocess.Popen(command, cwd='/mnt/storage', stdout=log, stderr=subprocess.STDOUT)
            state.update(stage=name, active_pid=child.pid)
            dump(OUT / 'run_status.json', state)
            rc = child.wait()
        (OUT / (name + '.exit_code.txt')).write_text(str(rc) + '\n')
        assert rc == 0, name
        state['completed'].append(name)
        state['active_pid'] = None
        dump(OUT / 'run_status.json', state)

    try:
        deadline = time.monotonic() + 7200
        while True:
            first = json.loads((EXP / 'runs/default_joint_v001/run_status.json').read_text())
            if first['status'] != 'running':
                break
            assert time.monotonic() < deadline, 'Official validation did not finish within coordinator wait'
            time.sleep(2)
        assert len(first['completed']) == 7, first
        if first['status'] != 'ok':
            assert 'Inspect actual default output mismatch' in first.get('error', ''), first
            run('verify_fresh_engine')
        # Mark coordinator as sealing now; collector records all other run states.
        run('collect_server_evidence')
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
