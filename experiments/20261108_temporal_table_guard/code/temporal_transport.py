"""Use existing transport for the sealed temporal-table job; --check is offline."""
import hashlib
import importlib.util
from pathlib import Path

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]


def main():
    path=ROOT/'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059':
        raise ValueError('Existing transport changed')
    spec=importlib.util.spec_from_file_location('temporal_existing_transport',path)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    previous.EXP,previous.ROOT=EXP,ROOT
    previous.FIXED=dict(server_base='/mnt/storage/experiments/20261108_temporal_table_guard/server_batches/temporal_v001',
        verify_command=['python','-B','code/server_temporal_batch.py','--bundle-root','.','--output','../deploy_plan_only'],
        execute_command=['python','-u','-B','bundle/code/server_temporal_batch.py','--bundle-root','bundle',
                         '--output','runs/temporal_v001','--execute'],
        status_paths=['runs/temporal_v001/batch_receipt.json'],timeout_seconds=2400)
    old_helper=previous.helper
    def helper():
        transport=old_helper()
        for name in ('preflight','deploy','launch','poll','collect'):
            original=getattr(transport,name)
            setattr(transport,name,lambda client,unused,cfg,action=original: action(client,'temporal_table_runtime',cfg))
        return transport
    previous.helper=helper
    return previous.main()


if __name__=='__main__':main()
