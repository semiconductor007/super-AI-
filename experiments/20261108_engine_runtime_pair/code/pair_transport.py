"""Use the existing sealed-job transport for one prepared engine comparison."""
import hashlib
import importlib.util
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
FIXED = dict(server_base='/mnt/storage/experiments/20261108_engine_runtime_pair/server_batches/pair_v001',
    verify_command=['python', '-B', 'code/server_pair.py', '--bundle-root', '.', '--output', '../deploy_plan_only'],
    execute_command=['python', '-u', '-B', 'bundle/code/server_pair.py', '--bundle-root', 'bundle',
                     '--output', 'runs/pair_v001', '--execute'],
    status_paths=['runs/pair_v001/batch_receipt.json'], timeout_seconds=1200)


def main():
    path = ROOT/'experiments/20261108_main_release_readiness/code/release_transport.py'
    # The transport is external analysis infrastructure, never a model dependency.
    expected = '989176f34ac0ae0e75544bda62b979d2d05f9659846de63290ee88e245834da7'
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError('Existing release transport changed')
    spec = importlib.util.spec_from_file_location('engine_pair_transport', path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.EXP, previous.ROOT, previous.FIXED = EXP, ROOT, FIXED
    previous.main()


if __name__ == '__main__':
    main()
