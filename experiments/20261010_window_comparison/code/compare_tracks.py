"""Check actual cached/new detector outputs before attributing changes to guard."""
import json
from pathlib import Path
from compare_cached import ROOT,EXP,read,w

old_exp=ROOT/'experiments/20261008_detector_foundation'
old_receipt=read(old_exp/'analysis/result_receipt_full_v2.json')
new_receipt=read(EXP/'analysis/result_receipt_guard_full_v1.json')
reports={}
def verified(p,receipt):
    rel=p.relative_to(ROOT).as_posix()
    assert w.gate.sha(p)==receipt['files'][rel]['sha256'],rel
    return p
for new_arm,old_arm in (('trained_guard','trained_with_ours'),('official_guard','official_with_ours')):
    result=[]
    for dataset in ('external','public'):
        folder=EXP/f'runs/guard_full_v1/{new_arm}_{dataset}/diagnostics'
        for p in sorted(folder.glob('*_track.jsonl')):
            q=old_exp/f'runs/full_v2/{old_arm}_{dataset}/diagnostics'/p.name
            verified(p,new_receipt);verified(q,old_receipt)
            a=[json.loads(s) for s in p.read_text(encoding='utf-8').splitlines()]
            b=[json.loads(s) for s in q.read_text(encoding='utf-8').splitlines()]
            assert len(a)==len(b) and [r['frame_id'] for r in a]==[r['frame_id'] for r in b]
            equal=sum(x==y for x,y in zip(a,b))
            numeric={k:max((abs(x[k]-y[k]) for x,y in zip(a,b) if x.get(k) is not None and y.get(k) is not None),default=None)
                     for k in ('x','y','confidence')}
            ev=p.with_name(p.name.replace('_track.jsonl','_events.json'))
            old_ev=q.with_name(q.name.replace('_track.jsonl','_events.json'))
            new_events=read(verified(ev,new_receipt));old_events=read(verified(old_ev,old_receipt))
            d=new_events['diagnostics'];old_d=old_events['diagnostics']
            result.append(dict(dataset=dataset,video_id=d['video_id'],frames=len(a),exact_equal_rows=equal,
                track_bytes_equal=w.gate.sha(p)==w.gate.sha(q),max_absolute_delta=numeric,
                visibility_difference_frames=sum(x['visible']!=y['visible'] for x,y in zip(a,b)),
                table_observations_exact_equal=d['table']['observations']==old_d['table']['observations'],
                guard_disabled=d['table']['agreement_guard']['disabled'],
                original_bounds=d['table']['agreement_guard']['original_bounds'],new_bounds=d['table_bounds'],
                event_list_exact_equal=new_events['events']==old_events['events']))
    reports[new_arm]=result
out=EXP/'analysis/track_equivalence_guard_full_v1.json'
with out.open('x',encoding='utf-8',newline='\n') as f:
    json.dump(dict(status='ok',by_arm=reports,
        old_receipt_sha256=w.gate.sha(old_exp/'analysis/result_receipt_full_v2.json'),
        new_receipt_sha256=w.gate.sha(EXP/'analysis/result_receipt_guard_full_v1.json'),
        source_sha256=w.gate.sha(Path(__file__)),
        scope='Actual outputs, not model equivalence proof for unseen inputs'),f,indent=2)
print(json.dumps({arm:dict(videos=len(rows),frames=sum(r['frames'] for r in rows),
    unequal_track_videos=sum(r['exact_equal_rows']!=r['frames'] for r in rows),
    guard_disabled_videos=[r['video_id'] for r in rows if r['guard_disabled']]) for arm,rows in reports.items()},indent=2))
