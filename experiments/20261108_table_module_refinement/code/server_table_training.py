"""Reuse the established subprocess/check runner for one fixed table-training job."""
import argparse
import os
from pathlib import Path
import signal
import sys

from public_heads_batch import command, clean_environment, save
import train_table_refined as trainer


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--bundle-root', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--execute', action='store_true')
    a = p.parse_args()
    bundle, output = a.bundle_root.resolve(), a.output.resolve()
    # The trainer's plan-only mode validates the exact images, split and initialization.
    check = [sys.executable, '-u', '-B', str(bundle/'code/train_table_refined.py'),
             '--bundle-root', str(bundle), '--output', str(output/'plan_check')]
    import subprocess
    subprocess.run(check, check=True)
    if not a.execute:
        return 0
    if os.name != 'posix':
        raise RuntimeError('GPU execution is restricted to the prepared Linux instance')
    def stop(signum, frame):
        raise KeyboardInterrupt('External stop')
    signal.signal(signal.SIGTERM, stop)
    env = clean_environment()
    runtime = Path('/mnt/storage/participant')
    checks = [(['nvidia-smi', '-L'], 'gpu_inventory'),
              (['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], 'gpu_busy')]
    for task in ('pingpang', 'basketball'):
        checks += [([sys.executable, '-B', str(runtime/task/'integrity.py'), '--verify'], task+'_integrity'),
                   ([sys.executable, '-B', str(runtime/task/'scripts/check_env.py')], task+'_environment')]
    for cmd, name in checks:
        result = command(cmd, output/'checks'/f'{name}.log', 120, env, cwd=bundle)
        if result['exit_code'] != 0 or result['stop_reason']:
            raise RuntimeError('Preflight failed: '+name)
        if name == 'gpu_busy' and (output/'checks/gpu_busy.log').read_text().strip():
            raise RuntimeError('GPU is occupied')
    run = [sys.executable, '-u', '-B', str(bundle/'code/train_table_refined.py'),
           '--bundle-root', str(bundle), '--output', str(output/'training'), '--execute']
    result = command(run, output/'training.log', 2250, env,
                     resource_path=output/'resource_samples.jsonl', cwd=bundle)
    save(output/'wrapper_receipt.json', result)
    return result['exit_code'] if result['exit_code'] else (1 if result['stop_reason'] else 0)


if __name__ == '__main__':
    raise SystemExit(main())
