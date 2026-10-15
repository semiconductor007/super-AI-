"""Fixed teammate rules on existing SIFT v006 evidence; no tuning or new inference."""
import collections
import io
import json
import statistics
import zipfile
from audit_saved_results import W, E, P, RUNTIME, read, lines, load_module, score_video

fusion=load_module('compat_fusion', RUNTIME/'z_joint_v001/fusion.py')
plane=load_module('compat_plane', RUNTIME/'z_plane_v001/evidence_filter.py')
short=load_module('strategies', RUNTIME/'z_gap_v001/strategies.py')
one=load_module('compat_one_sided', RUNTIME/'z_gap_v001/one_sided.py')
meta=read(P/'versions/v001/participant/pingpang/public_data/manifest.json')['videos']
gt=collections.defaultdict(list)
for row in lines((P/'versions/v001/participant/pingpang/public_data/gt_public.jsonl').read_bytes()):
    gt[row['video_id']].append(row)
their=collections.defaultdict(list)
for row in lines((P/'runs/Gap_A/predictions.jsonl').read_bytes()):
    their[row['video_id']].append({k:row[k] for k in ('frame_id','x','y')})
results={}
for arm in ('New_A','New_B'):
    angles=collections.defaultdict(collections.Counter)
    comparisons=[]
    for m in meta:
        vid=m['video_id']
        d=read(W/f'experiments/20261015_z_auto_trial/runs/preserving_full_v001/{arm}/diagnostics/{vid}_events.json')
        a=d['automatic_z']
        joint,_,_=fusion.supported_fuse(a['events'],a['current_2d'],a['candidates'],m['width'],m['height'])
        retained,_=plane.filter_events(joint,d,'plane3')
        retained,_=short.filter_events(retained,d,m,'short_gap_plane')
        retained,_=one.filter_events(retained,d,m)
        score=score_video(retained,gt[vid])
        angles[m['angle']].update({k:score[k] for k in ('tp','fp','fn','ignored','predictions')})
        comparisons.append(dict(video_id=vid,predictions_exact_to_teammate=retained==their[vid],**score))
    counts=collections.Counter()
    accuracy=0
    for x in angles.values():
        counts.update(x)
        accuracy+=25*2*x['tp']/(2*x['tp']+x['fp']+x['fn'])
    results[arm]=dict(**counts,accuracy=accuracy,angles=dict(angles),videos=comparisons,
                     all_15_predictions_exact_to_teammate=all(x['predictions_exact_to_teammate'] for x in comparisons))
previous=read(E/'analysis/saved_evidence_audit_v002.json')
ours=statistics.median(x['saved_total'] for x in previous['our_v006'].values())
theirs=statistics.median(previous['arms'][x]['total'] for x in ('Gap_A','Gap_B'))
accuracy_gain=previous['arms']['Gap_A']['stages']['final_gap']['accuracy']-previous['our_v006']['New_A']['score']['accuracy']
result=dict(status='ok',scope='One fixed compatibility replay on two saved SIFT v006 runs; not a new runtime or speed test',
            comparisons=results,reported_batch_score_decomposition=dict(our_total_median=ours,their_total_median=theirs,
                difference=theirs-ours,accuracy_component=accuracy_gain,speed_score_component=theirs-ours-accuracy_gain,
                speed_is_cross_batch_not_isolated_causal_benchmark=True),
            training=0,model_forwards=0,parameter_search=False)
out=E/'analysis/parent_compatibility.json';assert not out.exists()
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({arm:{k:v for k,v in r.items() if k not in ('videos','angles')} for arm,r in results.items()},indent=2))
