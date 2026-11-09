"""Use the existing sealed-job SSH transport for the fixed external130 job."""
import hashlib
import importlib.util
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
FIXED = dict(
    server_base='/mnt/storage/experiments/20261109_external130_fixed_comparison/server_batches/external130_v001',
    verify_command=['python', '-B', 'code/run_external130_batch.py', '--bundle-root', '.',
                    '--output', '../deploy_plan_only'],
    execute_command=['python', '-u', '-B', 'bundle/code/run_external130_batch.py', '--bundle-root', 'bundle',
                     '--output', 'runs/external130_v001', '--per-arm-seconds', '900', '--execute'],
    status_paths=['runs/external130_v001/batch_receipt.json'], timeout_seconds=3600)


def main():
    resume = '--resume-upload' in sys.argv
    if resume:
        sys.argv.remove('--resume-upload')
    path = ROOT/'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059':
        raise ValueError('Existing transport changed')
    spec = importlib.util.spec_from_file_location('external130_existing_transport', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.EXP, previous.ROOT, previous.FIXED = EXP, ROOT, FIXED
    old_helper = previous.helper

    def helper():
        transport = old_helper()
        for name in ('preflight', 'deploy', 'launch', 'poll', 'collect'):
            action = getattr(transport, name)
            if name == 'deploy' and resume:
                transport.deploy = lambda client, unused, cfg, action=action: action(
                    client, 'external130_runtime', cfg, resume=True)
            else:
                setattr(transport, name, lambda client, unused, cfg, action=action:
                        action(client, 'external130_runtime', cfg))
        return transport

    previous.helper = helper
    return previous.main()


if __name__ == '__main__':
    main()
