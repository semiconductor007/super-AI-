"""Install the approved fast overlay and verify the complete joint run."""

import getpass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
import zipfile


STAGE = PurePosixPath('/root/joint-final-20261110-v002')
RUN = STAGE / 'runs/selftest_fast_v003'
PYTHON = '/opt/conda/envs/conda_env/bin/python3'
OVERLAY = 'visual154_fast_overlay.zip'
OVERLAY_SHA = '7986f48b4254a68e2fb9002556252bec573e9b75afa48c7d10dbd51a8681c863'
PREFIX = 'participant/pingpang/participant/'
TASKS = ('pingpang', 'basketball')
OUTPUT_FILES = ('predictions.jsonl', 'run_status.json', 'run.log')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_overlay(path):
    if digest(path.read_bytes()) != OVERLAY_SHA:
        raise ValueError('Fast overlay differs from the validated package')
    with zipfile.ZipFile(path) as archive:
        overlay = json.loads(archive.read('fast_overlay_manifest.json'))
        files = {name: archive.read(PREFIX + name) for name in overlay['files']}
        if any(digest(data) != overlay['files'][name] for name, data in files.items()):
            raise ValueError('Overlay file hashes differ')
        return overlay, files


def atomic_replace(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
    try:
        temporary.chmod(path.stat().st_mode & 0o777)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def release():
    stage, run = Path(STAGE), Path(RUN)
    sys.path.insert(0, str(stage / 'control'))
    from captain_deploy import command, idle, manifest, read, require, save, sha, verify_tree

    overlay, files = verify_overlay(run / OVERLAY)
    base = manifest(stage / 'control/manifest.json')
    require(sha(stage / 'control/manifest.json') == overlay['base_manifest_sha256'], 'Wrong sealed base')
    source = Path('/') / PREFIX
    default = source / 'solution.py'
    previous = default.read_bytes()
    require(digest(previous) == overlay['original_default_sha256'], 'Default entry has already changed')
    verify_tree(base, deployed=True)
    idle()
    (run / 'gpu_inventory.log').write_bytes(subprocess.check_output(['nvidia-smi', '-L']))
    for task in TASKS:
        path = Path('/participant') / task
        for script, args in [('integrity.py', ['--verify']), ('scripts/check_env.py', [])]:
            command([PYTHON, '-B', str(path / script), *args], run / f'{task}_{Path(script).stem}.log', path)

    (run / 'previous_solution.py').write_bytes(previous)
    updated = dict(base, files=[item for item in base['files'] if item['path'] != PREFIX + 'solution.py'] + [
        dict(path=PREFIX + name, bytes=len(body), sha256=overlay['files'][name]) for name, body in files.items()])
    result = dict(started=time.time(), overlay_sha256=OVERLAY_SHA, tasks={}, active=False)
    switched = False
    try:
        for name, body in files.items():
            if name == 'solution.py':
                continue
            target = source / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open('xb') as stream:
                stream.write(body)
        atomic_replace(default, files['solution.py'])
        switched = True
        verify_tree(updated, deployed=True)
        inputs = run / 'input'
        inputs.mkdir()
        old_output = stage / 'runs/selftest_warm_v002/output'
        caches = {}
        for task in TASKS:
            (inputs / task).symlink_to('/participant/' + task + '/public_data', target_is_directory=True)
            cache = old_output / task / 'trt_cache'
            caches[task] = {p.relative_to(cache): sha(p) for p in cache.rglob('*.engine')}
            require(len(caches[task]) == 1, f'{task} cached engine missing or ambiguous')
            shutil.copytree(cache, run / 'output' / task / 'trt_cache')
        command(['/participant/run_all.sh', str(inputs), str(run / 'output')], run / 'console.log', '/participant')
        for task in TASKS:
            folder = run / 'output' / task
            status = read(folder / 'run_status.json')
            old = read(old_output / task / 'run_status.json')
            prediction = sha(folder / 'predictions.jsonl')
            require(status['status'] == 'ok' and status['validation']['n_errors'] == 0
                    and status['validation']['n_warnings'] == 0 and status['totals']['cpu_fallback'] == 0
                    and all(row['status'] == 'ok' for row in status['videos'])
                    and [(row['video_id'], row['frames']) for row in status['videos']]
                    == [(row['video_id'], row['frames']) for row in old['videos']], f'{task} failed or incomplete')
            require(status['solution_info']['backend'] == 'tensorrt_cached' and status['timing']['engine_build_sec'] == 0
                    and all(sha(folder / 'trt_cache' / p) == h for p, h in caches[task].items()), f'{task} engine changed')
            require(prediction == sha(old_output / task / 'predictions.jsonl'), f'{task} predictions differ')
            info = status['solution_info']
            if task == 'pingpang':
                require(prediction == overlay['predictions_sha256'] and 'cpu_fast_path' in info
                        and 'native_window_features' in info, 'Wrong pingpang entry or output')
                seal = base['deployment_seal']
                require(all(info['visual_calibration'][key] == seal[key]
                            for key in ('model_sha256', 'calibration_sha256', 'recipe_id')), 'Wrong visual weights')
            else:
                require(info['tracker'] == old['solution_info']['tracker'], 'Wrong basketball entry')
            result['tasks'][task] = dict(performance=status['performance'], videos=len(status['videos']),
                predictions_sha256=prediction, engines={str(p): h for p, h in caches[task].items()},
                files={name: sha(folder / name) for name in OUTPUT_FILES})
        verify_tree(updated, deployed=True)
        idle()
        result.update(active=True, completed=True, exit_code=0, default_sha256=sha(default))
    except BaseException:
        if switched:
            atomic_replace(default, previous)
        result.update(completed=False, exit_code=1, error=traceback.format_exc(),
                      previous_default_restored=sha(default) == overlay['original_default_sha256'])
        raise
    finally:
        result['ended'] = time.time()
        save(run / 'release_receipt.json', result)


def connect():
    sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko

    exp = Path(__file__).resolve().parents[1]
    archive = exp / 'runs/release_fast_v002' / OVERLAY
    verify_overlay(archive)
    script = Path(__file__).resolve()
    with paramiko.SSHClient() as client:
        client.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        client.connect('183.222.230.12', port=58299, username='root', password=getpass.getpass('Captain SSH password: '),
                       allow_agent=False, look_for_keys=False, timeout=12, auth_timeout=12)
        client.get_transport().set_keepalive(30)

        def ssh(command):
            _, out, err = client.exec_command(command)
            message = out.read().decode('utf-8', 'replace')
            error = err.read().decode('utf-8', 'replace')
            if out.channel.recv_exit_status() != 0:
                raise RuntimeError(error or message or command)
            return message

        ssh('mkdir ' + shlex.quote(str(RUN)))
        with client.open_sftp() as sftp:
            sftp.put(str(archive), str(RUN / OVERLAY))
            sftp.put(str(script), str(RUN / script.name))
        job = shlex.join([PYTHON, '-u', '-B', str(RUN / script.name), '--remote'])
        launch = shlex.quote(job + '; echo $? > exit_code.txt')
        ssh(f'cd {shlex.quote(str(RUN))} || exit 1; nohup bash -c {launch} > batch.log 2>&1 < /dev/null & echo $! > pid.txt')
        print('切换与完整联合自测已启动，复用原引擎，预计约90秒。', flush=True)
        _, out, _ = client.exec_command(f'cd {shlex.quote(str(RUN))} && while [ ! -s exit_code.txt ]; do sleep 5; done; cat batch.log; exit "$(cat exit_code.txt)"')
        for line in out:
            print(line.rstrip(), flush=True)
        exit_code = out.channel.recv_exit_status()
        destination = exp / 'runs' / RUN.name
        destination.mkdir(parents=True, exist_ok=False)
        files = ['release_receipt.json', 'pid.txt', 'exit_code.txt', 'batch.log', 'console.log', 'gpu_inventory.log', 'previous_solution.py']
        files += [f'{task}_{kind}.log' for task in TASKS for kind in ('integrity', 'check_env')]
        files += [f'output/{task}/{name}' for task in TASKS for name in OUTPUT_FILES]
        with client.open_sftp() as sftp:
            for name in files:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                try:
                    sftp.get(str(RUN / name), str(target))
                except FileNotFoundError:
                    if exit_code == 0:
                        raise
        if exit_code == 0:
            receipt = json.loads((destination / 'release_receipt.json').read_text(encoding='utf-8'))
            for task, record in receipt['tasks'].items():
                for name, expected in record['files'].items():
                    if digest((destination / 'output' / task / name).read_bytes()) != expected:
                        raise ValueError(f'Downloaded result differs: {task}/{name}')
            print(json.dumps(receipt, ensure_ascii=False), flush=True)
        return exit_code


if __name__ == '__main__':
    if sys.argv[1:] == ['--remote']:
        release()
    else:
        sys.exit(connect())
