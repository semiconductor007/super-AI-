"""Verify paired ball observations and account for cache/full output differences."""
import argparse
import json
from pathlib import Path


def load(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id
    b=rows(run/'B0/predictions.jsonl');c=rows(run/'E06_v001/predictions.jsonl')
    m=load(exp/'versions/v001/participant/pingpang/public_data/manifest.json')['videos']
    internal=[]
    for v in m:
        d=load(run/f'E06_v001/diagnostics/{v["video_id"]}_events.json')
        internal.extend(dict(video_id=v['video_id'],**p['event']) for p in d['decisions'])
    assert internal==b, 'Paired inherited baseline differs; cannot claim pure filter delta'
    assert all(p in b for p in c)
    scores={arm:load(run/f'{arm}/public_score.json') for arm in ('B0','E06_v001')}
    lost=[];gained=[]
    for v in m:
        before=next(p for p in scores['B0']['per_video'] if p['video_id']==v['video_id'])
        after=next(p for p in scores['E06_v001']['per_video'] if p['video_id']==v['video_id'])
        old={p['gt_line'] for p in before['matches']};new={p['gt_line'] for p in after['matches']}
        lost.extend(sorted(old-new));gained.extend(sorted(new-old))
    removed=[dict(p,prediction_line=i) for i,p in enumerate(b,1) if p not in c]
    fp=set(p for v in scores['B0']['per_video'] for p in v['fp_prediction_lines'])
    assert all(p['prediction_line'] in fp for p in removed)
    cache_diff={}
    for arm,current in [('B0',b),('E06_v001',c)]:
        old=rows(exp/f'runs/fixed_v001/{arm}/predictions.jsonl')
        oldmap={(p['video_id'],p['frame_id']):p for p in old};newmap={(p['video_id'],p['frame_id']):p for p in current}
        changed=[dict(old=oldmap[k],new=newmap[k]) for k in oldmap.keys() & newmap.keys() if oldmap[k]!=newmap[k]]
        cache_diff[arm]=dict(disappeared_event_frames=[oldmap[k] for k in oldmap.keys()-newmap.keys()],
            new_event_frames=[newmap[k] for k in newmap.keys()-oldmap.keys()],changed_coordinates_count=len(changed),
            maximum_same_frame_coordinate_difference_px=max((max(abs(p['old']['x']-p['new']['x']),abs(p['old']['y']-p['new']['y'])) for p in changed),default=0))
    # Isolate changed ball candidates versus changed table boxes in the extra
    # rejection relative to the previous cache; do not refit any threshold.
    olddiag=load(exp/'runs/fixed_v001/event_diagnostics.json');table_changes=[]
    for v in m:
        vid=v['video_id'];new=load(run/f'E06_v001/diagnostics/{vid}_events.json')
        if new['prior']!=olddiag[vid]['prior']:
            table_changes.append(dict(video_id=vid,cache_prior=olddiag[vid]['prior'],full_prior=new['prior']))
    result=dict(paired_internal_baseline_exact=True,preserved_selected_coordinates=True,lost_gt=lost,gained_gt=gained,
        removed_count=len(removed),removed_all_FP=True,removed=removed,cache_difference=cache_diff,
        table_priors_differing=table_changes,qualification='same-batch pure post-filter comparison; historical cache is a different inference batch')
    with (run/'verified_delta.json').open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:v for k,v in result.items() if k!='table_priors_differing'},ensure_ascii=False))
    print(json.dumps(dict(table_priors_differing_count=len(table_changes))))


if __name__=='__main__':main()
