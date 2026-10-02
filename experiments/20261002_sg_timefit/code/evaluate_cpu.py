"""CPU component diagnosis while GPU unavailable; no incomplete pose claims."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_sg_timefit'
DATA=ROOT/'participant/pingpang/public_data';OLD=ROOT/'experiments/20261002_contact_geometry/runs/full_candidate/outputs/pingpang'
sys.path.insert(0,str(ROOT/'participant/pingpang'));sys.path.insert(0,str(ROOT/'experiments/20261002_contact_geometry/code'))
from participant.trajectory_fit_v3.events import detect_events
from participant.table_contact_v2.events import detect_events as baseline_events
from evaluate_cached import summarize
from score import load_events


def main():
    out=EXP/'runs/cpu_sg_component';out.mkdir(parents=True,exist_ok=False);(out/'diagnostics').mkdir()
    videos=json.loads((DATA/'manifest.json').read_text())['videos'];gt=load_events(DATA/'gt_public.jsonl',{v['video_id']:v for v in videos},ground_truth=True)
    records={k:[] for k in ('baseline_without_wrists','sg_without_wrists','sg_all_candidates')};coverage=[]
    for v in videos:
        vid=v['video_id'];raw=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        old=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text());d=old['diagnostics']
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        baseline,_=baseline_events(a,d['table_bounds'],'independent_sides')
        replay,_=detect_events(a,d['table_bounds'],'independent_sides',post_mode='none');assert baseline==replay
        all_candidates=[]
        def capture(c):all_candidates.extend(c);return c,{}
        sg,diag=detect_events(a,d['table_bounds'],'independent_sides',capture,'sg5')
        for name,events in [('baseline_without_wrists',baseline),('sg_without_wrists',sg),('sg_all_candidates',all_candidates)]:records[name].extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
        coverage.append(dict(video_id=vid,new_pose_frames=len({c['frame_id'] for c in all_candidates}-{int(k) for k in d['candidate_filter']['poses']})))
        (out/'diagnostics'/f'{vid}.json').write_text(json.dumps(dict(events=sg,diagnostics=diag),indent=2))
    result={}
    for name,events in records.items():
        path=out/f'{name}_predictions.jsonl';path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        s=summarize(path,videos,gt);s['scope']='CPU diagnosis: wrist filter disabled in both compared variants; all_candidates is recall ceiling before NMS, not a deployable output.'
        (out/f'{name}_score_accuracy_only.json').write_text(json.dumps(s,ensure_ascii=False,indent=2));result[name]=dict(accuracy=s['accuracy_out_of_75'],totals=s['totals'],per_angle=s['per_angle'])
    (EXP/'analysis/cpu_sg_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(EXP/'analysis/new_pose_coverage.json').write_text(json.dumps(coverage,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
