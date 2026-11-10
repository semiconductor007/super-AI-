"""Full121 deployment refit, only after the source-held-out sprint decision."""
import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback

import train_source_balanced as robust
base=robust.base
EXP=robust.EXP
ROOT=robust.ROOT
PLAN=EXP/'analysis/deployment_plan_v001.json'
spec=importlib.util.spec_from_file_location('channel_original_deployment',base.EXP/'code/fit_deployment.py')
original=importlib.util.module_from_spec(spec);spec.loader.exec_module(original)


def prepare():
    assert not PLAN.exists()
    sources=[Path(__file__),Path(robust.__file__),Path(base.__file__),EXP/'protocol_v001.json',base.ALLOW]
    fits={}
    for kind in ('dense','window'):
        data=base.load_dataset(base.EXP/'runs/dataset_v002',kind)
        _,_,index,windows,supervision,_,_,_=data
        fold=original.full_fold(base,kind,index,supervision)
        groups,bg,legal=base.membership(kind,index,windows,supervision,fold)
        _,_,balance=robust.fold_weights(kind,index,windows,groups,bg)
        norm,member,report=original.old_assets(base,kind)
        sources.extend([norm,member,report,data[0]/'manifest.json'])
        fits[kind]=dict(fold=fold,physical_training_events=len(groups),event_variants=sum(len(g['variants']) for g in groups),source_balance=balance,normalization_source=base.relative(norm),normalization_sha256=base.sha(norm),legal_rows_sha256=base.digest_rows(legal))
    base.save(PLAN,dict(prepared_utc=datetime.now(timezone.utc).isoformat(),fits=fits,configuration={**base.TRAINING,'threads':1},source_sha256={base.relative(p):base.sha(p) for p in sources},public15_used=False,protected33_used=False,external130_used=False,activation='Only execute after source-held-out candidate is retained for evaluation',completed_fits=0))
    print(dict(plan=base.relative(PLAN),physical_events={k:v['physical_training_events'] for k,v in fits.items()},training_fits=0),flush=True)


def execute(kind,output):
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    plan=base.read(PLAN)
    for path,sha in plan['source_sha256'].items():assert base.sha(ROOT/path)==sha,path
    output.mkdir(parents=True,exist_ok=False)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,completed=False,public15_used=False,protected33_used=False,external130_used=False,training_videos=121,planned_fits=1,completed_fits=0,plan_sha256=base.sha(PLAN))
    base.save(output/'run_status.json',status);start=time.perf_counter()
    try:
        data=base.load_dataset(base.EXP/'runs/dataset_v002',kind)
        fold=original.full_fold(base,kind,data[2],data[4]);assert fold==plan['fits'][kind]['fold']
        norm,member,_=original.old_assets(base,kind)
        base.old_normalization=lambda requested_kind,unused_fold:(norm,member)
        def no_evaluation(model,requested_kind,x,z,windows,unused_fold,directory):
            assert requested_kind==kind and not unused_fold['held_out_rows']
            base.save(directory/'held_out.npz',dict(evaluation_performed=False,reason='full121 deployment; no held-out predictions'))
        base.predict_held=no_evaluation
        fitdir=output/'fit'
        receipt=robust.fit(data,kind,fold,fitdir,base.runtime_modules())
        (fitdir/'held_out.npz').rename(fitdir/'no_evaluation.json')
        checkpoint=torch.load(fitdir/'model.pt',map_location='cpu',weights_only=True)
        checkpoint.pop('held_out_family');checkpoint.update(full_development_fit=True,training_videos=121,checkpoint_selection='fixed_epoch80_no_evaluation')
        torch.save(checkpoint,fitdir/'model.pt')
        receipt.pop('fold_id');receipt.pop('held_out_family')
        receipt['no_evaluation_receipt_sha256']=receipt.pop('held_out_sha256')
        receipt.update(model_sha256=base.sha(fitdir/'model.pt'),training_fits=1,training_videos=121,full_development_fit=True,public15_used=False,protected33_used=False,external130_used=False,normalization_fits=0)
        base.save(fitdir/'fit_result.json',receipt)
        base.save(fitdir/'provenance.json',dict(receipt,source_sha256=plan['source_sha256'],plan_sha256=base.sha(PLAN)))
        status.update(completed=True,completed_fits=1,exit_code=0)
    except Exception:status.update(exit_code=1,error=traceback.format_exc());raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-start)
        base.save(output/'run_status.json',status);(output/'exit_code.txt').write_text(str(status['exit_code'])+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();action=p.add_mutually_exclusive_group(required=True);action.add_argument('--prepare',action='store_true');action.add_argument('--execute',action='store_true');p.add_argument('--kind',choices=('dense','window'));p.add_argument('--output',type=Path);p.add_argument('--plan',type=Path);a=p.parse_args()
    if a.plan:PLAN=a.plan
    if a.prepare:prepare()
    else:
        if not a.kind or not a.output:p.error('--execute requires --kind and --output')
        execute(a.kind,a.output)
