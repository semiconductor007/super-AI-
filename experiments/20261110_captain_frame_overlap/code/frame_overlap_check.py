"""Same-engine A/B/B/A on the captain, with the deployed entry left available."""

import getpass
import argparse
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys


STAGE = PurePosixPath('/root/joint-final-20261110-v002')
RUN = STAGE / 'runs/prefetch_abba_v001'
PYTHON = '/opt/conda/envs/conda_env/bin/python3'
A = 'participant.visual_calibration_v001.solution:Solution'
B = 'participant.visual_overlap_v001:Solution'
MODULE = 'visual_overlap_v001.py'
SUPPORT = ()
MARKER = 'frame_overlap'
ARMS = [('A1', A), ('B1', B), ('B2', B), ('A2', A)]


def benchmark():
    run = Path(RUN)
    stage = Path(STAGE)
    sys.path.insert(0, str(stage / 'control'))
    from captain_deploy import command, idle, manifest, read, require, save, sha, verify_tree

    idle()
    doc = manifest(stage / 'control/manifest.json')
    verify_tree(doc, deployed=True)
    for task in ('pingpang', 'basketball'):
        source = Path('/participant') / task
        command([PYTHON, '-B', str(source / 'integrity.py'), '--verify'], run / f'{task}_integrity.log', source)
        command([PYTHON, '-B', str(source / 'scripts/check_env.py')], run / f'{task}_env.log', source)

    runtime = run / 'pingpang'
    shutil.copytree('/participant/pingpang', runtime, copy_function=os.link, symlinks=True)
    for name in (MODULE, *SUPPORT):
        target = runtime / 'participant' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(run / name, target)
    previous = stage / 'runs/selftest_warm_v002/output/pingpang'
    cache = previous / 'trt_cache'
    engines = {p.relative_to(cache): sha(p) for p in cache.rglob('*.engine')}
    require(len(engines) == 1, 'Expected the one existing ball engine')
    expected = [(x['video_id'], x['n_frames']) for x in read(runtime / 'public_data/manifest.json')['videos']]
    baseline = sha(previous / 'predictions.jsonl')
    results = []
    for label, entry in ARMS:
        output = run / label
        shutil.copytree(cache, output / 'trt_cache')
        print(label, entry, flush=True)
        command([PYTHON, '-B', str(runtime / 'run.py'), '--input', str(runtime / 'public_data'),
                 '--output', str(output), '--solution', entry, '--decoder', 'gpu'], output / 'console.log', runtime)
        status = read(output / 'run_status.json')
        require(status['status'] == 'ok' and status['validation']['n_errors'] == 0
                and status['validation']['n_warnings'] == 0 and status['totals']['cpu_fallback'] == 0
                and [(v['video_id'], v['frames']) for v in status['videos']] == expected
                and all(v['status'] == 'ok' for v in status['videos']), f'{label} incomplete')
        require(status['solution_info']['backend'] == 'tensorrt_cached'
                and status['timing']['engine_build_sec'] == 0
                and all(sha(output / 'trt_cache' / p) == h for p, h in engines.items()), f'{label} engine changed')
        require((MARKER in status['solution_info']) == (entry == B), f'{label} loaded wrong entry')
        if SUPPORT:
            require('native_window_features' in status['solution_info'], f'{label} missing native-window fast path')
        predictions = sha(output / 'predictions.jsonl')
        results.append(dict(label=label, performance=status['performance'], predictions=predictions))
        save(run / 'comparison.json', dict(results=results, baseline=baseline, candidate_sha256=sha(run / MODULE),
            support_sha256={name: sha(run / name) for name in SUPPORT},
            engines={str(p): h for p, h in engines.items()}))
        print(label, status['performance']['infer_fps'], 'FPS', 'same predictions' if predictions == baseline else 'predictions differ', flush=True)
    verify_tree(doc, deployed=True)
    idle()


def connect():
    sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko

    exp = Path(__file__).resolve().parents[1]
    root = exp.parents[1]
    module_dir = root / 'participant/pingpang/participant'
    with paramiko.SSHClient() as client:
        client.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        client.connect('183.222.230.12', port=58299, username='root', password=getpass.getpass('Captain SSH password: '),
                       allow_agent=False, look_for_keys=False, timeout=12, auth_timeout=12)
        client.get_transport().set_keepalive(30)

        def ssh(cmd):
            _, out, err = client.exec_command(cmd)
            result = out.read().decode('utf-8', 'replace')
            error = err.read().decode('utf-8', 'replace')
            if out.channel.recv_exit_status() != 0:
                raise RuntimeError(error or result or cmd)
            return result

        ssh('mkdir ' + shlex.quote(str(RUN)))
        for directory in sorted({str((RUN / name).parent) for name in SUPPORT} - {str(RUN)}):
            ssh('mkdir -p ' + shlex.quote(directory))
        with client.open_sftp() as sftp:
            for name in (MODULE, *SUPPORT):
                sftp.put(str(module_dir / name), str(RUN / name))
            sftp.put(__file__, str(RUN / Path(__file__).name))
        command = shlex.join([PYTHON, '-u', '-B', str(RUN / Path(__file__).name), '--remote', *sys.argv[1:]])
        launch = f'cd {shlex.quote(str(RUN))} || exit 1; nohup bash -c {shlex.quote(command + "; echo $? > exit_code.txt")} > batch.log 2>&1 < /dev/null & echo $! > pid.txt'
        ssh(launch)
        print(f'队长号验证已启动，共 {len(ARMS)} 次公开集运行。', flush=True)
        # Attach to completed evidence, so disconnecting does not stop the batch.
        _, out, _ = client.exec_command(f'cd {shlex.quote(str(RUN))} && while [ ! -s exit_code.txt ]; do sleep 5; done; cat batch.log; exit "$(cat exit_code.txt)"')
        for line in out:
            print(line.rstrip(), flush=True)
        result = out.channel.recv_exit_status()
        destination = exp / 'runs' / RUN.name
        destination.mkdir(parents=True, exist_ok=False)
        with client.open_sftp() as sftp:
            for name in ['comparison.json', 'batch.log', 'exit_code.txt', 'pid.txt']:
                try:
                    sftp.get(str(RUN / name), str(destination / name))
                except FileNotFoundError:
                    pass
            for label, _ in ARMS:
                (destination / label).mkdir()
                for name in ('console.log', 'run_status.json', 'predictions.jsonl'):
                    try:
                        sftp.get(str(RUN / label / name), str(destination / label / name))
                    except FileNotFoundError:
                        pass
        print(destination, flush=True)
        return result


def main():
    global RUN, B, MODULE, SUPPORT, MARKER, ARMS
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--remote', action='store_true')
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument('--cv-threads', action='store_true')
    variants.add_argument('--fast-cpu', action='store_true')
    variants.add_argument('--combined', action='store_true')
    args = parser.parse_args()
    if args.cv_threads:
        RUN = STAGE / 'runs/cv_threads_v001'
        B = 'participant.visual_cv_threads_v001:Solution'
        MODULE = 'visual_cv_threads_v001.py'
        MARKER = 'opencv_thread_limit'
        ARMS = [('B1', B), ('B2', B)]
    elif args.fast_cpu or args.combined:
        if args.combined:
            RUN = STAGE / 'runs/fast_combined_v002'
            B = 'participant.visual_fast_v002:Solution'
            MODULE = 'visual_fast_v002.py'
            SUPPORT = ('visual_fast_cpu_v001.py', 'visual_native_window_v001/solution.py',
                       'visual_native_window_v001/features.py')
        else:
            RUN = STAGE / 'runs/fast_cpu_v001'
            B = 'participant.visual_fast_cpu_v001:Solution'
            MODULE = 'visual_fast_cpu_v001.py'
        MARKER = 'cpu_fast_path'
        ARMS = [('B1', B), ('B2', B)]
    if args.remote:
        benchmark()
    else:
        sys.exit(connect())


if __name__ == '__main__':
    main()
