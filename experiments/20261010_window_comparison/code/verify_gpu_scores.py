"""Recompute collected four-run scores locally with the frozen contract."""
import argparse
import json
from pathlib import Path
from compare_cached import ROOT,EXP,read,save,w,verify_scope

ap=argparse.ArgumentParser();ap.add_argument('--mirror',type=Path,required=True);a=ap.parse_args()
scorer=w.load_scorer(a.mirror)
meta,rows,full_meta=verify_scope(read(EXP/'analysis/five_window_contract.json'))
gt=w.gate.load_external_gt(EXP/'analysis/five_window_GT.jsonl',meta,scorer,False)
comparison=read(EXP/'runs/guard_full_v1/comparison.json')
reports={}
for name,expected in comparison['reports'].items():
    output=EXP/'runs/guard_full_v1'/name
    if name.endswith('external'):
        pred=scorer.load_events(output/'predictions.jsonl',full_meta)
        actual={vid:w.score_window(pred[vid],gt[vid],rows[vid],scorer) for vid in meta}
        assert actual==expected['by_video'],name
        pooled=scorer.prf(*[sum(r[k] for r in actual.values()) for k in ('tp','fp','fn')])
        assert pooled==expected['pooled'],name
        reports[name]=dict(status='exact_counts_and_matches',pooled=pooled)
    else:
        actual=scorer.evaluate(ROOT/'participant/pingpang/public_data/manifest.json',ROOT/'participant/pingpang/public_data/gt_public.jsonl',
            output/'predictions.jsonl',output/'run_status.json')
        for key in ('aggregate_event_metrics','per_angle','per_video','scores'):
            assert actual[key]==expected[key],(name,key)
        reports[name]=dict(status='exact_counts_matches_and_score',scores=actual['scores'])
save(EXP/'analysis/local_score_verification_guard_full_v1.json',dict(status='passed',reports=reports,
    source_sha256=w.gate.sha(Path(__file__)),comparison_sha256=w.gate.sha(EXP/'runs/guard_full_v1/comparison.json'),
    GPU_runs=0,training_runs=0,claim='Numerical replay verifies computation, not independent annotation accuracy or hidden-test performance'))
print(json.dumps(dict(status='passed',verified_runs=len(reports))))
