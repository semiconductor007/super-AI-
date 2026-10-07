"""Per-video paired metrics, explicit missing-coordinate policy, no contest points."""
import math
def score_video(pred,gt,scorer):
    known=[dict(g,_line=g.get('_line',i+1)) for i,g in enumerate(gt) if g['valid']]
    unknown=[g for g in gt if not g['valid']]
    assert all(math.isfinite(g['x']) and math.isfinite(g['y']) for g in known)
    assert all(g['x'] is None and g['y'] is None for g in unknown)
    raw=scorer.score_events(pred,known)
    fp_lines=set(raw['fp_prediction_lines'])
    neutral=[p.get('_line',i+1) for i,p in enumerate(pred)
             if p.get('_line',i+1) in fp_lines and any(abs(p['frame_id']-g['frame_id'])<=1 for g in unknown)]
    main=scorer.prf(raw['tp'],raw['fp']-len(neutral),raw['fn'])
    main.update(valid_coordinate_gt=len(known),missing_coordinate_gt=len(unknown),neutral_prediction_lines=neutral,
                matches=raw['matches'],fp_prediction_lines=sorted(fp_lines-set(neutral)),fn_gt_lines=raw['fn_gt_lines'])
    sensitivity=scorer.prf(raw['tp'],raw['fp'],raw['fn'])
    sensitivity['description']='Count unpaired predictions near missing-coordinate events as FP; same known GT subset, sensitivity only'
    adjacency=[[i for i,g in enumerate(gt) if abs(p['frame_id']-g['frame_id'])<=1] for p in pred]
    pairs=scorer.maximum_matching(adjacency,len(gt))
    timing=scorer.prf(len(pairs),len(pred)-len(pairs),len(gt)-len(pairs))
    timing['all_bounce_gt']=len(gt)
    return dict(primary_known_coordinate_gt=main,unmasked_sensitivity=sensitivity,timing_all_gt=timing)
def aggregate(rows):
    result={}
    for metric in ['primary_known_coordinate_gt','unmasked_sensitivity','timing_all_gt']:
        tp=sum(r[metric]['tp'] for r in rows);fp=sum(r[metric]['fp'] for r in rows);fn=sum(r[metric]['fn'] for r in rows)
        f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0
        result[metric]=dict(tp=tp,fp=fp,fn=fn,micro_f1=f1,macro_f1=sum(r[metric]['f1'] for r in rows)/len(rows),
                            precision=tp/(tp+fp) if tp+fp else 0,recall=tp/(tp+fn) if tp+fn else 0)
    result['missing_coordinate_gt']=sum(r['primary_known_coordinate_gt']['missing_coordinate_gt'] for r in rows)
    result['valid_coordinate_gt']=sum(r['primary_known_coordinate_gt']['valid_coordinate_gt'] for r in rows)
    return result
def timing_capacity(gt,n_frames,min_gap=6):
    """Optimistic count allowed by ±1frame windows and fixed >=6 frame output spacing."""
    last=-min_gap;count=0
    for g in sorted(gt,key=lambda g:g['frame_id']):
        earliest=max(0,g['frame_id']-1,last+min_gap)
        if earliest<=min(n_frames-1,g['frame_id']+1):count+=1;last=earliest
    return count
