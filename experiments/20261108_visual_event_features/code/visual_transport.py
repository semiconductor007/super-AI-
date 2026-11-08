"""The prepared visual batch through unchanged existing bounded SSH helpers."""
import hashlib
import importlib.util
from pathlib import Path
import sys

EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]

def main():
    resume='--resume-training' in sys.argv
    if resume: sys.argv.remove('--resume-training')
    path=ROOT/'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
    if hashlib.sha256(path.read_bytes()).hexdigest()!='a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059':
        raise ValueError('Existing transport changed')
    spec=importlib.util.spec_from_file_location('visual_existing_transport',path)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    previous.EXP,previous.ROOT=EXP,ROOT
    previous.FIXED=dict(server_base='/mnt/storage/experiments/20261108_visual_event_features/server_batches/visual_v001',
        verify_command=['python','-B','code/server_visual_batch.py','--bundle-root','.','--output','../deploy_plan_only'],
        execute_command=['python','-u','-B','bundle/code/server_visual_batch.py','--bundle-root','bundle','--output','runs/research_v001','--execute'],
        status_paths=['runs/research_v001/batch_receipt.json','runs/research_v001/training/run_status.json'],timeout_seconds=5400)
    if resume:
        previous.FIXED['server_base']='/mnt/storage/experiments/20261108_visual_event_features/server_batches/visual_v002'
    original_helper=previous.helper
    def helper():
        transport=original_helper()
        for name in ('preflight','deploy','launch','poll','collect'):
            fn=getattr(transport,name)
            setattr(transport,name,lambda client,unused,cfg,action=fn: action(client,'visual_features',cfg))
        return transport
    previous.helper=helper
    return previous.main()

if __name__=='__main__': main()
