"""One contact-preserving local quadratic ranking ablation, no SG combination."""
import json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_sg_timefit'
DATA=ROOT/'participant/pingpang/public_data';OLD=ROOT/'experiments/20261002_contact_geometry/runs/full_candidate/outputs/pingpang'
sys.path.insert(0,str(ROOT/'participant/pingpang'));sys.path.insert(0,str(ROOT/'experiments/20261002_contact_geometry/code'))
from participant.trajectory_fit_v3.events import detect_events,quadratic_rank
from participant.table_contact_v2.events import detect_events as baseline_events
from participant.table_contact_v2.wrists import WristFilter
from evaluate_cached import summarize
from score import load_events


def main():
    out=EXP/'runs/cached_quad_rank';out.mkdir(parents=True,exist_ok=False);(out/'diagnostics').mkdir()
    plan=dict(hypothesis='SG smeared contact impulses; local continuous piecewise quadratic evidence may select better contact times without smoothing.',post_mode='quad_rank',change='Ranking only, unchanged candidates/thresholds/raw outputs/weights/wrist veto/NMS gap',window_radius_original_frames=4,minimum_original_samples_per_side=3,fit_models='single quadratic xy:6 coefficients; continuous piecewise quadratic xy:10 coefficients',penalty='BIC-style n_obs*ln(SSE/n_obs)+k*ln(n_obs), n_obs=2N',score='.45 confidence+.55 sigmoid((BIC_smooth-BIC_corner)/n_obs); not calibrated probability',insufficient_support='keep original score',sg_applied=False,parameter_grid=False,training=False,public_gt_use='Development structural selection, not held-out',selection_rule='Overall improvement and no >.01 absolute angle F1 loss')
    (EXP/'quadratic_experiment_plan.json').write_text(json.dumps(plan,indent=2))
    # No-GT contact timing probe and finite/rank fallback probe.
    rng=np.random.default_rng(20261002);t=np.arange(15,dtype=float)
    segment=np.column_stack([t,30+2*t+rng.normal(0,.1,len(t)),80-3*np.abs(t-6)+rng.normal(0,.2,len(t)),np.ones((len(t),3))])
    probes={str(i):quadratic_rank(segment,segment[i],.9,.8)[1] for i in (5,6,7)}
    assert probes['6']['bic_gain']>max(probes['5']['bic_gain'],probes['7']['bic_gain'])
    _,short=quadratic_rank(segment[:4],segment[2],.9,.8);assert not short['applied']
    (EXP/'analysis/quadratic_synthetic.json').write_text(json.dumps(probes,indent=2))
    config=json.loads((ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').read_text())
    wrist=WristFilter.__new__(WristFilter);wrist.config=config['pose']
    videos=json.loads((DATA/'manifest.json').read_text())['videos'];gt=load_events(DATA/'gt_public.jsonl',{v['video_id']:v for v in videos},ground_truth=True)
    records={k:[] for k in ('baseline','quad_rank')};diagnostics=[]
    for v in videos:
        vid=v['video_id'];raw=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        old=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text());d=old['diagnostics']
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        poses={int(k):row for k,row in d['candidate_filter']['poses'].items()}
        candidate_sets=[]
        def callback(candidates):
            candidate_sets.append({(c['frame_id'],c['x'],c['y']) for c in candidates})
            assert {c['frame_id'] for c in candidates}<=set(poses)
            return wrist.filter_with_poses(candidates,poses,(v['width'],v['height']))
        baseline,_=baseline_events(a,d['table_bounds'],'independent_wrists',callback);assert baseline==old['events'],vid
        quad,diag=detect_events(a,d['table_bounds'],'independent_wrists',callback,'quad_rank')
        assert candidate_sets[0]==candidate_sets[1],vid
        for name,events in [('baseline',baseline),('quad_rank',quad)]:records[name].extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
        (out/'diagnostics'/f'{vid}.json').write_text(json.dumps(dict(events=quad,diagnostics=diag),indent=2))
        diagnostics.append(dict(video_id=vid,candidate_set_exactly_unchanged=True,events_before=len(baseline),events_after=len(quad),fitted=sum(r['applied'] for r in diag['quadratic_ranking'])))
    result={}
    for name,events in records.items():
        path=out/f'{name}_predictions.jsonl';path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        s=summarize(path,videos,gt);(out/f'{name}_score_accuracy_only.json').write_text(json.dumps(s,ensure_ascii=False,indent=2));result[name]=dict(accuracy=s['accuracy_out_of_75'],totals=s['totals'],per_angle=s['per_angle'])
    (EXP/'analysis/cached_quad_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));(EXP/'analysis/candidate_set_check.json').write_text(json.dumps(diagnostics,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
