"""Replay predeclared dense-only and dense+window source-balanced checkpoints."""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import sys
import time
import traceback

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(ROOT/'experiments/20261109_contact_visual_evidence/code'))
from replay_visual_pair import adapt,fixed
sys.path.insert(0,str(ROOT/'experiments/20261109_hierarchical_contact/code'))
from replay_hierarchy import score


def run(args):
    import torch
    torch.set_num_threads(1)
    allowed,videos,folds,priors,config,table,digests=fixed.load_fixed_inputs()
    runtime=ROOT/'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0,str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime
    # Scheduling may hand off after a completed fold. Every fixed fold is
    # checked below; interrupted worker receipts remain as historical evidence.
    for path in sorted((args.fit_root/'workers').glob('*/run_status.json')):
        receipt=fixed.read(path)
        assert not any(receipt[k] for k in ('protected33_used','public15_used','external130_used'))
        fixed.tracked(path,digests)
    ref=fixed.TABLE_RUN/'LOFO/CHANNEL'
    seal=fixed.read(fixed.TABLE_RUN/'prediction_seal.json')
    fixed.tracked(ref/'predictions_by_video.json',digests,seal['prediction_sha256']['LOFO/CHANNEL'])
    reference={r['video_id']:r['events'] for r in fixed.read(ref/'predictions_by_video.json')}
    for path in (EXP/'protocol_v001.json',Path(__file__).resolve()):fixed.tracked(path,digests)
    dataset=adapt.EXP/'runs/dataset_v002'
    dense,window=(adapt.load_dataset(dataset/k) for k in ('dense','window'))
    h=fixed.h; observations=h.grouped_jsonl(h.RESERVOIR/'runtime/observations.jsonl',allowed)
    arms={k:[] for k in ('CHANNEL_TABLE','DENSE_SOURCE_BALANCED','SOURCE_BALANCED_CHANNEL_TABLE')}
    fit_receipts=[]
    for fold in folds:
        fid=fold['fold_id']
        old_d=adapt.EXP/f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
        old_w=adapt.EXP/f'runs/lofo_v001/window/folds/{fid:02d}'
        new_d=args.fit_root/f'dense/folds/{fid:02d}'
        new_w=args.fit_root/f'window/folds/{fid:02d}'
        for directory in (old_d,old_w,new_d,new_w):
            for name in ('model.pt','normalization.json'):fixed.tracked(directory/name,digests)
        for kind,directory in (('dense',new_d),('window',new_w)):
            receipt=fixed.read(directory/'fit_result.json')
            assert receipt['fold_id']==fid and receipt['held_out_family']==fold['held_out_family'] and receipt['epochs']==80
            assert fixed.sha(directory/'model.pt')==receipt['model_sha256']
            assert fixed.sha(directory/'normalization.json')==fixed.sha((old_d if kind=='dense' else old_w)/'normalization.json')
            membership=fixed.read(directory/'membership.json')
            assert set(membership['fold']['train_video_ids'])==set(fold['train_video_ids'])
            assert set(membership['fold']['held_out_video_ids'])==set(fold['held_out_video_ids'])
            fit_receipts.append(receipt)
        models={
            'CHANNEL_TABLE':Runtime(old_d/'model.pt',old_d/'normalization.json',old_w/'model.pt',old_w/'normalization.json'),
            'DENSE_SOURCE_BALANCED':Runtime(new_d/'model.pt',new_d/'normalization.json',old_w/'model.pt',old_w/'normalization.json'),
            'SOURCE_BALANCED_CHANNEL_TABLE':Runtime(new_d/'model.pt',new_d/'normalization.json',new_w/'model.pt',new_w/'normalization.json')}
        gap=GapRuntime(adapt.GAP/f'weights/fold_{fid:02d}.json')
        for vid in sorted(fold['held_out_video_ids']):
            inputs,rows,windows=adapt.prepare_inputs(dense,window,vid,'augmented')
            for name,model in models.items():
                original=model.predict_prepared(inputs,rows,windows)
                added=gap.apply(videos[vid],observations[vid],original['events'])
                events,_=table(added['events'],priors[vid],config)
                arms[name].append(dict(video_id=vid,events=events))
            assert adapt.identity(arms['CHANNEL_TABLE'][-1]['events'])==adapt.identity(reference[vid]),f'Baseline mismatch: {vid}'
        print(f'fold {fid:02d} replay complete',flush=True)
    outputs={}
    for name,rows in arms.items():
        out=args.output/name;out.mkdir();fixed.write_predictions(out,rows)
        outputs[name]=fixed.sha(out/'predictions_by_video.json')
    fixed.write(args.output/'prediction_seal.json',dict(prediction_sha256=outputs,input_sha256=digests))
    timeline=fixed.read(h.RESERVOIR/'training/timeline.json')
    scorer=h.load_module('source_balance_temporal_evaluator',h.SCORER)
    summary=dict(development_videos=len(allowed),control_frame_pts_xy_exact=True,training_fits=len(fit_receipts),epochs=sum(r['epochs'] for r in fit_receipts),optimizer_steps=sum(r['optimizer_steps'] for r in fit_receipts),fit_seconds_sum=sum(r['fit_seconds'] for r in fit_receipts),comparisons={},input_sha256=digests)
    for metric,tol in (('strict',0.0),('40ms',.04)):
        results={name:score(scorer,timeline,rows,tol) for name,rows in arms.items()}
        for name,result in results.items():fixed.write(args.output/name/f'{metric}.json',result)
        differences={name:h.outcome_difference(results['CHANNEL_TABLE'],result) for name,result in results.items() if name!='CHANNEL_TABLE'}
        fixed.write(args.output/f'{metric}_differences.json',differences)
        summary['comparisons'][metric]=dict(arms={name:adapt.compact(result) for name,result in results.items()},differences={name:dict(recovered=len(d['recovered_event_ids']),lost=len(d['lost_event_ids']),new_fp=len(d['new_fp_predictions']),removed_fp=len(d['removed_fp_predictions'])) for name,d in differences.items()})
    fixed.write(args.output/'summary.json',summary)
    print({metric:{name:value['metrics'] for name,value in result['arms'].items()} for metric,result in summary['comparisons'].items()},flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--fit-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    args.fit_root=args.fit_root.resolve();args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();status=dict(started_utc=datetime.now(timezone.utc).isoformat(),completed=False,command=sys.argv,public15_used=False,protected33_used=False,external130_used=False)
    fixed.write(args.output/'run_status.json',status)
    try:run(args);status.update(completed=True,exit_code=0)
    except Exception:status.update(exit_code=1,error=traceback.format_exc());raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-started)
        fixed.write(args.output/'run_status.json',status);(args.output/'exit_code.txt').write_text(str(status['exit_code'])+'\n')

if __name__=='__main__':main()
