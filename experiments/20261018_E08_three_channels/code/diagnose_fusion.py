"""Reproducible positive-ball error categories and strict-interior sensitivity check."""
import argparse,collections,json,pathlib
import numpy as np
from analyze_channels import targets,read,save


def hit(point,target):
    return bool(point is not None and point['conf']>=.75 and np.linalg.norm(np.array([point['x'],point['y']])-target)<=3)


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);manifest=read(a.manifest);reasons=collections.Counter();examples=[];counts={}
    for video in manifest['videos']:
        vid=video['video_id'];pred=read(a.fusion/(vid+'_predictions.json'));truth,_=targets(video);n=video['num_frames']
        c={'eligible':0,'baseline_hits':0,'candidate_hits':0,'gain':0,'loss':0}
        for f,target in sorted(truth.items()):
            if f>=len(pred['candidate']):continue
            b=pred['baseline'][f];p=pred['candidate'][f];before=hit(b,target);after=hit(p,target)
            if before and not after:
                reason='no_.7_detection' if p is None else ('below_.75_confidence' if p['conf']<.75 else 'position_error_gt3grid')
                reasons[reason]+=1;examples.append({'video_id':vid,'frame_id':f,'type':'loss','reason':reason,'baseline':b,'candidate':p,'GT_grid':target.tolist()})
            elif after and not before:examples.append({'video_id':vid,'frame_id':f,'type':'gain','reason':'recovered_at_.75','baseline':b,'candidate':p,'GT_grid':target.tolist()})
            if 2<=f<=n-3:
                c['eligible']+=1;c['baseline_hits']+=before;c['candidate_hits']+=after;c['gain']+=after and not before;c['loss']+=before and not after
        counts[vid]=c
    union={};ns={v['video_id']:v['num_frames'] for v in manifest['videos']}
    for line in (a.mapping/'frame_observations.jsonl').read_text(encoding='utf-8').splitlines():
        row=json.loads(line);vid=row['video_id']
        if 2<=row['frame_id']<=ns[vid]-3:
            baseline=row['baseline_error_grid'];helped=(baseline is None or baseline>3) and any(r['channel']!=1 and r['error_grid'] is not None and r['error_grid']<=3 for r in row['channels'])
            union[vid]=union.get(vid,0)+int(helped)
    save(a.output/'error_breakdown.json',{'loss_reasons':dict(reasons),'examples':examples,'chosen_after_results_for_diagnosis_only':True})
    save(a.output/'interior_check.json',{'strict_interior_all_three_real_contexts_at_confidence_.75':counts,
        'aggregate':{key:sum(c[key] for c in counts.values()) for key in next(iter(counts.values()))},
        'complementary_interior_hits_at_.7':union,'not_used_to_change_prototype':True})
    print(json.dumps({'loss_reasons':dict(reasons),'interior_net':sum(c['gain']-c['loss'] for c in counts.values())}))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','fusion','mapping','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
