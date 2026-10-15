"""Prepared official complete benchmark: 2D reference plus old/new ABBA.

Requires explicit resource/environment preflight before launch. No instance control.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p, x): p.write_bytes((json.dumps(x, indent=2)+'\n').encode())
def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--trt-cache-from', default='full_v001')
    ap.add_argument('--plan', action='store_true')
    a = ap.parse_args()
    w = a.workspace
    e = w/'experiments/20261015_z_auto_trial'
    run = e/'runs'/a.run_id
    arms = [('Current2D', 'v003', 'participant.e05_gap_v001.solution:Solution'),
            ('Old_A', 'v003', 'participant.z_auto_v001.solution:Solution'),
            ('New_A', 'v004', 'participant.z_auto_v001.solution:Solution'),
            ('New_B', 'v004', 'participant.z_auto_v001.solution:Solution'),
            ('Old_B', 'v003', 'participant.z_auto_v001.solution:Solution')]
    commands = []
    for name, version, module in arms:
        task = e/'versions'/version/'participant/pingpang'
        commands.append(dict(arm=name, version=version, module=module, cwd=str(task),
            args=[sys.executable, str(task/'run.py'), '--input', str(w/'participant/pingpang/public_data'),
                  '--output', str(run/name), '--solution', module, '--decoder', 'gpu']))
    if a.plan:
        print(json.dumps(dict(sequence=commands, cuda_numeric_check_first=True, training_runs=0), indent=2))
        return
    run.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', pid=os.getpid(), started_at=now(), commands=commands,
                 full_inference_runs_completed=0, training_runs=0, active_pid=None,
                 source_manifests={v: hashlib.sha256((e/'versions'/v/'source_manifest.json').read_bytes()).hexdigest() for v in ['v003', 'v004']},
                 execution_sources={name: hashlib.sha256((e/'code'/name).read_bytes()).hexdigest() for name in
                     ['run_acceleration.py', 'check_acceleration_gpu.py', 'analyze_acceleration.py', 'hydrate_server.py', 'frozen_scorer.py']})
    state['host_cpu_count']=os.cpu_count()
    state['cpu_affinity']=sorted(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else None
    quota=Path('/sys/fs/cgroup/cpu.max')
    state['cgroup_cpu_max']=quota.read_text().strip() if quota.exists() else None
    dump(run/'batch_status.json', state)
    def call(args, console, cwd=None, env=None):
        with console.open('x', encoding='utf-8') as stream:
            process = subprocess.Popen(args, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            state['active_pid'] = process.pid
            dump(run/'batch_status.json', state)
            code = process.wait()
        state['active_pid']=None
        dump(run/'batch_status.json', state)
        return code
    try:
        for version in ['v003', 'v004']:
            code = call([sys.executable, str(e/'code/hydrate_server.py'), '--workspace', str(w), '--version', version], run/f'hydrate_{version}.log')
            assert code==0, f'{version} hydration failed'
        code = call([sys.executable, '-I', str(e/'code/check_acceleration_gpu.py'), '--workspace', str(w), '--output', str(run/'cuda_numeric_check.json')], run/'cuda_numeric_check.log')
        assert code==0 and read(run/'cuda_numeric_check.json')['status']=='ok', 'CUDA numeric check failed'
        source_cache = e/'runs'/a.trt_cache_from/'trt_shared_cache'
        assert source_cache.is_dir(), 'Specify the checked existing TRT cache'
        cache = run/'trt_shared_cache'
        cache.symlink_to(source_cache.resolve(), target_is_directory=True)
        for command in commands:
            name = command['arm']
            state['active_arm']=name
            output = run/name
            output.mkdir()
            (output/'trt_cache').symlink_to(cache.resolve(), target_is_directory=True)
            env = os.environ.copy()
            env.pop('SOLUTION', None)
            env['PYTHONPATH']=command['cwd']+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            snapshot = subprocess.run(['nvidia-smi', '--query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu,clocks.sm', '--format=csv'], capture_output=True, text=True)
            (output/'gpu_before.txt').write_text(snapshot.stdout+snapshot.stderr, encoding='utf-8')
            code = call(command['args'], output/'console.log', cwd=command['cwd'], env=env)
            (output/'exit_code.txt').write_bytes((str(code)+'\n').encode())
            state.setdefault('exit_codes', {})[name]=code
            if code: raise RuntimeError(name+' official complete inference failed')
            state['full_inference_runs_completed'] += 1
            dump(run/'batch_status.json', state)
            args = [sys.executable, str(e/'code/frozen_scorer.py'), '--manifest', str(w/'participant/pingpang/public_data/manifest.json'),
                    '--gt', str(w/'participant/pingpang/public_data/gt_public.jsonl'), '--predictions', str(output/'predictions.jsonl'),
                    '--run-status', str(output/'run_status.json'), '--output', str(output/'score.json')]
            assert call(args, output/'score_console.log')==0, name+' scoring failed'
        state.update(status='ok', finished_at=now(), exit_code=0)
        dump(run/'batch_status.json', state)
        code = call([sys.executable, str(e/'code/analyze_acceleration.py'), '--workspace', str(w), '--run-id', a.run_id], run/'analysis_console.log')
        assert code==0, 'Full comparison or same-flow check failed'
    except BaseException as ex:
        state.update(status='failed', finished_at=now(), exit_code=1, error=f'{type(ex).__name__}: {ex}')
        raise
    finally:
        state['active_pid']=None
        dump(run/'batch_status.json', state)
        (run/'exit_code.txt').write_bytes((str(state.get('exit_code'))+'\n').encode())


if __name__=='__main__': main()
