"""One frozen tail-support replay from existing development121 three-channel evidence."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
sys.path.insert(0,str(ROOT/'experiments/20261109_hierarchical_contact/code'))
from replay_hierarchy import adapt,fixed,score
from tail_inputs import add_tail


def run(out):
    import torch
    torch.set_num_threads(1)
    allowed,videos,folds,priors,config,table,digests=fixed.load_fixed_inputs()
    runtime=ROOT/'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0,str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.channel_adaptation_v001.inputs import build_view_inputs
    from participant.channel_adaptation_v001.selector import replace_observations
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime
    h=fixed.h
    channels_path=h.PROBE/'native_frame_channels.jsonl'
    for path in [EXP/'protocol_v001.json',Path(__file__),EXP/'code/tail_inputs.py',channels_path]:
        fixed.tracked(path,digests)
    for path in sorted((runtime/'participant').rglob('*.py')):
        fixed.tracked(path,digests)
    ref=fixed.TABLE_RUN/'LOFO/CHANNEL'
    seal=fixed.read(fixed.TABLE_RUN/'prediction_seal.json')
    fixed.tracked(ref/'predictions_by_video.json',digests,seal['prediction_sha256']['LOFO/CHANNEL'])
    reference={r['video_id']:r['events'] for r in fixed.read(ref/'predictions_by_video.json')}
    weights=fixed.read(adapt.EXP/'runs/evaluation_v001/prediction_seal.json')['weights_sha256']
    paths_by_fold={}
    for fold in folds:
        fid=fold['fold_id']
        dw=adapt.EXP/f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
        ww=adapt.EXP/f'runs/lofo_v001/window/folds/{fid:02d}'
        paths=[base/name for base in (dw,ww) for name in ('model.pt','normalization.json')]
        gp=adapt.GAP/f'weights/fold_{fid:02d}.json'
        for path in [*paths,gp]:fixed.tracked(path,digests,weights[h.relative(path)])
        paths_by_fold[fid]=(paths,gp)
    fixed.write(out/'input_seal.json',dict(sealed_utc=datetime.now(timezone.utc).isoformat(),input_sha256=digests,
        scope='development121 only, no new fitting and no other-pool access'))
    obs=h.grouped_jsonl(h.RESERVOIR/'runtime/observations.jsonl',allowed)
    anchors=h.grouped_jsonl(h.RESERVOIR/'runtime/candidates.jsonl',allowed)
    channels=h.grouped_jsonl(channels_path,allowed)
    arms={k:[] for k in ('CHANNEL_TABLE','CHANNEL_TABLE_TAIL_CH2')}
    receipts=[]
    for fold in folds:
        paths,gp=paths_by_fold[fold['fold_id']]
        model,gap=Runtime(*paths),GapRuntime(gp)
        for vid in sorted(fold['held_out_video_ids']):
            video=videos[vid]
            augmented,_=replace_observations(video,obs[vid],channels[vid])
            original=build_view_inputs(video,obs[vid],augmented,anchors[vid],view='augmented')
            enhanced,receipt=add_tail(video,augmented,channels[vid],original)
            decisions={}
            for arm,p in [('CHANNEL_TABLE',original),('CHANNEL_TABLE_TAIL_CH2',enhanced)]:
                d=model.predict_prepared(p['inputs'],p['window_rows'],p['window_windows'])
                filled=gap.apply(video,obs[vid],d['events'])
                final,_=table(filled['events'],priors[vid],config)
                arms[arm].append(dict(video_id=vid,events=final))
                decisions[arm]=dict(dense=len(d['dense_events']),window=len(d['window_events']),final=len(final),
                    final_tail_selected=any(e['frame_id']==video['frame_count']-1 for e in final))
            if adapt.identity(arms['CHANNEL_TABLE'][-1]['events']) != adapt.identity(reference[vid]):
                raise ValueError('Original chain frame/PTS/XY mismatch: '+vid)
            if not receipt['added']:
                assert adapt.identity(arms['CHANNEL_TABLE'][-1]['events'])==adapt.identity(arms['CHANNEL_TABLE_TAIL_CH2'][-1]['events'])
            receipts.append(dict(video_id=vid,**receipt,decisions=decisions))
        print('Completed source fold',fold['fold_id'],flush=True)
    hashes={}
    for arm,rows in arms.items():
        (out/arm).mkdir()
        fixed.write_predictions(out/arm,rows)
        hashes[arm]=fixed.sha(out/arm/'predictions_by_video.json')
    fixed.write(out/'prediction_seal.json',dict(sealed_utc=datetime.now(timezone.utc).isoformat(),predictions=hashes,
        input_seal_sha256=fixed.sha(out/'input_seal.json'),baseline_frame_pts_xy_exact=True))
    fixed.write(out/'receipts.json',receipts)
    timeline=fixed.read(h.RESERVOIR/'training/timeline.json')
    scorer=h.load_module('sprint_tail_scorer',h.SCORER)
    summary=dict(videos=121,baseline_frame_pts_xy_exact=True,tail_reliable=sum(r['added'] for r in receipts),
        changed_existing_feature_rows=sum(len(r['changed_existing_feature_frames']) for r in receipts),
        tail_output_count=sum(r['decisions']['CHANNEL_TABLE_TAIL_CH2']['final_tail_selected'] for r in receipts),comparisons={})
    for name,tol in [('strict',0.0),('40ms',0.04)]:
        results={a:score(scorer,timeline,rows,tol) for a,rows in arms.items()}
        for a,v in results.items():fixed.write(out/a/(name+'.json'),v)
        if name=='strict':assert adapt.compact(results['CHANNEL_TABLE'])==adapt.compact(fixed.read(ref/'strict.json'))
        differences=h.outcome_difference(results['CHANNEL_TABLE'],results['CHANNEL_TABLE_TAIL_CH2'])
        fixed.write(out/(name+'_differences.json'),differences)
        summary['comparisons'][name]=dict(arms={a:adapt.compact(v) for a,v in results.items()},
            recovered=len(differences['recovered_event_ids']),lost=len(differences['lost_event_ids']),
            new_fp=len(differences['new_fp_predictions']),removed_fp=len(differences['removed_fp_predictions']))
    fixed.write(out/'summary.json',summary)
    fixed.write(EXP/'analysis/result_v001.json',summary)
    print({k:summary[k] for k in ('tail_reliable','changed_existing_feature_rows','tail_output_count')},flush=True)
    for name,cmp in summary['comparisons'].items():print(name,{a:v['metrics'] for a,v in cmp['arms'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,completed=False,exit_code=1,
        training_runs=0,protected33_used=False,public15_used=False,external130_used=False,visual_model_forwards=0)
    start=time.perf_counter()
    try:run(a.output);status.update(completed=True,exit_code=0)
    except Exception:status['error']=traceback.format_exc();raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-start)
        fixed.write(a.output/'run_status.json',status)
        (a.output/'exit_code.txt').write_text(str(status['exit_code'])+'\n')
