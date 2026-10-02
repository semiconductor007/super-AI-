"""Exact cached-event equality and required-pose-query count, independent of GT."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_sg_timefit'
OLD=ROOT/'experiments/20261002_contact_geometry/runs/full_candidate/outputs/pingpang'
sys.path.insert(0,str(ROOT/'participant/pingpang'))
from participant.table_contact_v2.events import detect_events
from participant.table_contact_v2.wrists import WristFilter
from participant.contact_lazy_v3.scheduling import lazy_nms


def main():
    plan=dict(hypothesis='Demand-driven wrist query scheduling preserves veto-before-NMS output exactly for frozen pose values while reducing inference.',change='Scheduling only; original thresholds/scores/output xy/fid unchanged',batch_size=4,selection_rule='Exact cached equality, full-run accuracy no worse, full runtime faster',public_parameter_search=False,weights_changed=False,training=False)
    (EXP/'lazy_experiment_plan.json').write_text(json.dumps(plan,indent=2))
    # The highest score can be vetoed; it must not suppress the next candidate.
    toy=[dict(frame_id=f,score=s,x=0.,y=0.) for f,s in [(10,.9),(12,.8),(14,.7),(20,.6),(21,.5),(22,.4),(23,.3),(24,.2),(25,.1)]]
    toy_events,_=lazy_nms(toy,lambda c:{},lambda c,p:(c['frame_id']!=10,dict(frame_id=c['frame_id'])),4,6)
    assert [c['frame_id'] for c in toy_events]==[12,20]
    cfg=json.loads((ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').read_text())
    wrist=WristFilter.__new__(WristFilter);wrist.config=cfg['pose']
    videos=json.loads((ROOT/'participant/pingpang/public_data/manifest.json').read_text())['videos'];rows=[]
    for v in videos:
        vid=v['video_id'];raw=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        saved=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text());d=saved['diagnostics'];poses={int(k):r for k,r in d['candidate_filter']['poses'].items()}
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw]);candidates=[]
        def capture(c):candidates.extend(c);return c,{}
        detect_events(a,d['table_bounds'],'independent_wrists',capture)
        def infer(c):return {p['frame_id']:poses[p['frame_id']] for p in c}
        def classify(c,p):
            kept,e=wrist.filter_with_poses([c],p,(v['width'],v['height']));return bool(kept),e['evidence'][0]
        events,lazy=lazy_nms(candidates,infer,classify,4,6);assert events==saved['events'],vid
        rows.append(dict(video_id=vid,events_exactly_equal=True,raw_candidates=len(candidates),pose_frames=lazy['pose_frames'],avoided=lazy['avoided_pose_frames'],pose_batches=lazy['pose_batches']))
    summary=dict(videos=len(rows),all_events_exactly_equal=True,old_pose_frames=sum(r['raw_candidates'] for r in rows),new_pose_frames=sum(r['pose_frames'] for r in rows),rows=rows)
    (EXP/'analysis/lazy_equivalence.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
