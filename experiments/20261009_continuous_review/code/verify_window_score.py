"""Adversarial checks of coverage, boundary and duplicate-event handling."""
import argparse
import copy
import json
import tempfile
from pathlib import Path
import window_score as w


def point(fid,x=100,y=100,valid=True,line=1):
    return dict(frame_id=fid,x=x,y=y,valid=valid,_line=line)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mirror',type=Path,required=True)
    a=ap.parse_args();scorer=w.load_scorer(a.mirror);passed=[]
    row=dict(frame_range=[100,200],reviewed_frame_range=[99,201])
    def check(name,pred,gt,counts):
        got=w.score_window(pred,gt,row,scorer)
        assert tuple(got[k] for k in ('tp','fp','fn'))==counts,(name,got)
        passed.append(name)
    check('context_prediction_can_match_core',[point(99)],[point(100)],(1,0,0))
    check('context_duplicate_cannot_create_core_FP',[point(99,line=1),point(100,line=2)],[point(100)],(1,0,0))
    check('core_duplicate_is_FP',[point(100,line=1),point(101,line=2)],[point(100)],(1,1,0))
    check('outside_context_is_never_matched',[point(98)],[point(100)],(0,0,1))
    check('end_boundary_context_GT_neutralizes_core_prediction',[point(199)],[point(200)],(0,0,0))
    check('empty_GT_still_counts_core_FP',[point(110)],[],(0,1,0))
    check('localized_invalid_GT_neutralizes_prediction',[point(110)],[point(110,valid=False)],(0,0,0))
    # Two competing predictions: use non-neutral prediction for TP, leave the
    # prediction near context/ignore GT neutral. Input order must not matter.
    ps=[point(100,x=100,line=1),point(100,x=140,line=2)]
    gs=[point(100,x=120,line=1),point(99,x=70,line=2)]
    check('core_valid_priority_then_neutral',ps,gs,(1,0,0))
    check('core_valid_priority_order_independent',list(reversed(ps)),gs,(1,0,0))
    check('augmenting_matching_retains_maximum_TP',[point(110,x=100,line=1),point(110,x=60,line=2)],
        [point(110,x=100,line=1),point(110,x=145,line=2)],(2,0,0))
    try:w.score_window([], [point(201)],row,scorer)
    except ValueError:passed.append('GT_outside_review_rejected')
    else:raise AssertionError('Outside GT was accepted')
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        def asset(name,obj):
            p=root/name;p.write_text(json.dumps(obj),encoding='utf-8')
            return dict(path=name,sha256=w.gate.sha(p))
        manifest=asset('manifest.json',dict(videos=[dict(video_id='v',n_frames=300)]))
        gt=asset('GT.json',[])
        plan=asset('plan.json',dict(windows=[dict(video_id='v',target_frame_range=[100,200])]))
        ev=asset('evidence.json',dict(synthetic_fixture=True))
        review=dict(status='completed',model_outputs_hidden=True,reviewer='synthetic tester',
            method='synthetic gate fixture, not real annotation',evidence=ev,frame_range=[99,201])
        c=dict(schema_version=1,metric='covered_window_f1',manifest=manifest,ground_truth=gt,review_plan=plan,
            videos=[dict(video_id='v',**row,annotation_completeness='complete',reviews=[review,copy.deepcopy(review)],
                         unresolved_events=0,target_definition='synthetic tabletop point')])
        w.verify(c,root);passed.append('complete_synthetic_contract_accepted')
        for name,mutate,exc in [
            ('incomplete_GT_rejected',lambda q:q['videos'][0].update(annotation_completeness='unknown'),w.gate.IncompleteCoverage),
            ('unresolved_event_rejected',lambda q:q['videos'][0].update(unresolved_events=1),w.gate.IncompleteCoverage),
            ('one_review_rejected',lambda q:q['videos'][0].update(reviews=[review]),w.gate.IncompleteCoverage),
            ('partial_review_rejected',lambda q:q['videos'][0]['reviews'][1].update(frame_range=[100,200]),w.gate.IncompleteCoverage),
            ('model_visible_review_rejected',lambda q:q['videos'][0]['reviews'][1].update(model_outputs_hidden=False),w.gate.IncompleteCoverage),
            ('window_change_rejected',lambda q:q['videos'][0].update(frame_range=[101,200]),ValueError),
            ('hash_change_rejected',lambda q:q['ground_truth'].update(sha256='0'*64),ValueError)]:
            q=copy.deepcopy(c);mutate(q)
            try:w.verify(q,root)
            except exc:passed.append(name)
            else:raise AssertionError(name)
        duplicate=asset('duplicate.json',dict(windows=[dict(video_id='v',target_frame_range=[100,200])]*2))
        q=copy.deepcopy(c);q['review_plan']=duplicate
        try:w.verify(q,root)
        except ValueError:passed.append('duplicate_planned_video_rejected')
        else:raise AssertionError('duplicate plan accepted')
    out=dict(status='passed',checks=len(passed),cases=passed,synthetic_only=True,
        annotation_completeness_certified=False,scorer_sha256=w.gate.SCORER_SHA,
        helper_sha256=w.gate.sha(Path(w.__file__)))
    dest=w.ROOT/'experiments/20261009_continuous_review/analysis/window_score_checks.json'
    with dest.open('xb') as f:f.write((json.dumps(out,indent=2)+'\n').encode())
    print(json.dumps(out,indent=2))


if __name__=='__main__':main()
