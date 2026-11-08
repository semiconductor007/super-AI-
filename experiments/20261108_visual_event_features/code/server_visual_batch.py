"""One prepared visit: fixed visual cache and paired source-held-out heads.

Plan-only by default. No complete competition inference, deployment fit,
threshold selection, public scoring or protected33 use.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import time
import traceback

from public_heads_batch import command, clean_environment, contained, exact, save

EXPERIMENT = 'experiments/20261108_visual_event_features'
DENSE = 'experiments/20261105_coverage_aware_events/runs/dataset_v001'

def read(path): return json.loads(Path(path).read_text(encoding='utf-8'))

def verify(bundle):
    inventory=read(bundle/'PAYLOAD_MANIFEST.json')
    names=[r['path'] for r in inventory['files']]
    if len(names)!=len(set(names)): raise ValueError('Duplicate payload paths')
    for row in inventory['files']:
        path=contained(bundle,row['path']);exact(path,row['sha256'])
        if path.stat().st_size!=row['bytes']: raise ValueError('Payload size changed')
    plan=read(bundle/'data/batch_plan.json')
    if (plan['schema']!='visual_feature_batch.v1' or plan['fits']!=20 or
            plan['protected33_used'] or plan['full121_fit'] or plan['public15_inference']):
        raise ValueError('Batch scope differs')
    project=bundle/'workspace'; exp=project/EXPERIMENT
    feature_plan=exp/'runs/plan_v001/plan.json'
    exact(feature_plan,plan['feature_plan_sha256'])
    features=read(feature_plan)
    allowed=set(read(project/'experiments/20261102_research_foundation/data/development_videos.json')['video_ids'])
    if {v['video_id'] for v in features['videos']}!=allowed or len(allowed)!=121:
        raise ValueError('Wrong development video inventory')
    if features['counts']['candidates']!=17028: raise ValueError('Wrong candidate count')
    return plan,project,exp,feature_plan

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle-root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--execute',action='store_true')
    args=parser.parse_args();bundle=args.bundle_root.resolve();output=args.output.resolve()
    output.mkdir(parents=True,exist_ok=False);started=time.perf_counter()
    report=dict(completed=False,execute_requested=args.execute,started_utc=datetime.now(timezone.utc).isoformat(),
        training_fits_planned=20,training_fits_completed=0,scoring_runs=0,public15_used=False,
        protected33_used=False,full121_fit=False,steps=[])
    try:
        plan,project,exp,feature_plan=verify(bundle)
        encoder=exp/'code/visual_encoder.py'; trainer=exp/'code/train_visual_pair.py'
        weights=exp/'runs/pretrained_v001/mobilenet_v3_small-047dcff4.pth'
        reuse=plan.get('reuse_visual_cache');cache=Path(reuse) if reuse else output/'features'; dataset=project/DENSE
        steps=[('cuda_semantics',[sys.executable,'-B',str(trainer),'--check-semantics','--device','cuda',
                    '--output',str(output/'cuda_semantics.json')],120),
               ('visual_cache',[sys.executable,'-u','-B',str(encoder),'--plan',str(feature_plan),
                    '--expected-plan-sha256',plan['feature_plan_sha256'],'--video-root',plan['server_video_root'],
                    '--weights',str(weights),'--output',str(cache),'--device','cuda:0','--batch-size','64','--execute'],900),
               ('training_plan',[sys.executable,'-B',str(trainer),'--prepare-plan','--dataset',str(dataset),
                    '--visual-cache',str(cache),'--device','cuda','--output',str(output/'training_plan.json')],180),
               ('paired_training',[sys.executable,'-u','-B',str(trainer),'--execute','--dataset',str(dataset),
                    '--visual-cache',str(cache),'--device','cuda','--prepared-plan',str(output/'training_plan.json'),
                    '--output',str(output/'training')],4500)]
        if reuse:
            if plan.get('fast_cuda') is not True: raise ValueError('Execution amendment is required')
            if args.execute: exact(cache/'feature_manifest.json',plan['reused_cache_manifest_sha256'])
            steps=[(name,cmd+['--fast-cuda'],timeout) for name,cmd,timeout in steps if name!='visual_cache']
        save(output/'commands.json',{name:cmd for name,cmd,_ in steps})
        if not args.execute:
            report.update(plan_validated=True,exit_code=0);return 0
        if sys.platform!='linux': raise ValueError('Real batch requires original Linux GPU environment')
        signal.signal(signal.SIGTERM,lambda s,f: (_ for _ in ()).throw(KeyboardInterrupt('Batch terminated')))
        env=clean_environment();env.update(CUDA_VISIBLE_DEVICES='0',CUBLAS_WORKSPACE_CONFIG=':4096:8')
        official=Path('/mnt/storage/participant')
        checks=[('gpu_inventory',['nvidia-smi','-L']),
                ('gpu_busy',['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])]
        for task in ('pingpang','basketball'):
            checks.extend([(task+'_integrity',[sys.executable,'-B',str(official/task/'integrity.py'),'--verify']),
                           (task+'_environment',[sys.executable,'-B',str(official/task/'scripts/check_env.py')])])
        checks.append(('visual_dependencies',[sys.executable,'-B','-c',
            'import av,torch,torchvision,PIL; print(av.__version__,torch.__version__,torchvision.__version__,PIL.__version__); assert torch.cuda.is_available()']))
        for name,cmd in checks:
            result=command(cmd,output/'checks'/(name+'.log'),120,env,cwd=official)
            if result['exit_code']!=0 or result['stop_reason']: raise RuntimeError('Check failed: '+name)
            if name=='gpu_busy' and (output/'checks/gpu_busy.log').read_text().strip():
                raise RuntimeError('Existing GPU workload')
        for name,cmd,timeout in steps:
            report['active_step']=name;save(output/'batch_receipt.json',report)
            result=command(cmd,output/(name+'.log'),timeout,env,
                resource_path=output/(name+'_resources.jsonl'),cwd=project)
            report['steps'].append(dict(name=name,**result))
            if result['exit_code']!=0 or result['stop_reason']: raise RuntimeError('Prepared step failed: '+name)
        cache_receipt=read(cache/'feature_manifest.json');fit=read(output/'training/report.json')
        if not cache_receipt['complete'] or cache_receipt['counts']['valid_feature_rows']!=17028:
            raise ValueError('Incomplete visual evidence')
        if fit['training_fits']!=20 or not read(output/'training/run_status.json')['completed']:
            raise ValueError('Incomplete paired training')
        report.update(completed=True,exit_code=0,training_fits_completed=20,
            actual_image_forward_calls=0 if reuse else cache_receipt['counts']['model_forward_calls'],
            actual_encoded_images=0 if reuse else cache_receipt['counts']['valid_feature_rows'],
            reused_visual_cache=bool(reuse),
            local_full_chain_evaluation_pending=True)
        verify(bundle)
        return 0
    except BaseException as exc:
        report.update(exit_code=1,error=str(exc),traceback=traceback.format_exc())
        return 1
    finally:
        report.update(finished_utc=datetime.now(timezone.utc).isoformat(),batch_wall_seconds=time.perf_counter()-started)
        save(output/'batch_receipt.json',report)

if __name__=='__main__': raise SystemExit(main())
