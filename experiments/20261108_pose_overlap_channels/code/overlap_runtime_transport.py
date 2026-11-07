"""Use the existing prepared-job transport for the fixed reader-only batch."""
import hashlib
import importlib.util
from pathlib import Path
import sys

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / 'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
PREVIOUS_SHA = 'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059'


def main():
    if hashlib.sha256(PREVIOUS.read_bytes()).hexdigest() != PREVIOUS_SHA:
        raise ValueError('Existing transport entry changed')
    spec = importlib.util.spec_from_file_location('reader_previous_transport', PREVIOUS)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.EXP, previous.ROOT = EXP, ROOT
    previous.FIXED = dict(
        server_base='/mnt/storage/experiments/20261108_pose_overlap_channels/server_batches/overlap_public15_v001',
        verify_command=['python','-B','code/server_pose_overlap_batch.py','--bundle-root','.','--output','../deploy_plan_only'],
        execute_command=['python','-u','-B','bundle/code/server_pose_overlap_batch.py','--bundle-root','bundle',
                         '--output','runs/overlap_public15_v001','--execute'],
        status_paths=['runs/overlap_public15_v001/batch_receipt.json'], timeout_seconds=1800)
    if not any(a == '--packet' or a.startswith('--packet=') for a in sys.argv[1:]):
        sys.argv.extend(['--packet', str(EXP / 'runs/packet_v001')])
    return previous.main()


if __name__ == '__main__':
    main()
