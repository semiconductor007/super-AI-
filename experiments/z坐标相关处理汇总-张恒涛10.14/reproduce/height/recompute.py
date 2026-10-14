#!/usr/bin/env python3
"""Re-score four saved arms using only Python's standard library."""
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def equal(actual, expected, path='root'):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), path
        for k in expected: equal(actual[k], expected[k], path+'.'+k)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), path
        for i,(a,e) in enumerate(zip(actual,expected)): equal(a,e,f'{path}[{i}]')
    elif isinstance(expected, float):
        assert isinstance(actual,(int,float)) and math.isclose(actual,expected,rel_tol=0,abs_tol=1e-12), (path,actual,expected)
    else:
        assert actual == expected, (path,actual,expected)

def main():
    expected = read(HERE/'expected.json')
    for rel,h in expected['input_sha256'].items():
        assert sha(HERE/rel) == h, 'File changed: '+rel
    spec=importlib.util.spec_from_file_location('saved_frozen_scorer',HERE/'frozen_scorer.py')
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    manifest=read(HERE/'manifest.json')
    by_id={m['video_id']:m for m in manifest['videos']}
    gt=scorer.load_events(HERE/'gt_public.jsonl',by_id,ground_truth=True)
    computed={}
    for arm in ('baseline','soft_025','soft_050','soft_100'):
        pred=scorer.load_events(HERE/'predictions'/f'{arm}.jsonl',by_id)
        pv=[{'video_id':m['video_id'],'angle':m['angle'],**scorer.score_events(pred[m['video_id']],gt[m['video_id']])} for m in manifest['videos']]
        def aggregate(selected):
            counts={k:sum(v[k] for v in selected) for k in ('tp','fp','fn','predictions','valid_gt','ignored_gt','ignored_predictions')}
            return {**counts,**scorer.prf(counts['tp'],counts['fp'],counts['fn'])}
        pa=[{'angle':a,**aggregate([v for v in pv if v['angle']==a])} for a in scorer.ANGLES]
        full={'aggregate_event_metrics':aggregate(pv),'per_angle':pa,'per_video':pv,'accuracy_out_of_75':sum(25*v['f1'] for v in pa),'performance_out_of_25':None,'total_out_of_100':None}
        equal(full,expected['arms'][arm],arm)
        computed[arm]=full
    print('PASS: all 4 arms exactly match saved counts, GT/prediction identities, per-view scores and per-video matching (float tolerance 1e-12).')
    for arm,full in computed.items():
        m=full['aggregate_event_metrics']
        print(f"{arm}: {full['accuracy_out_of_75']:.8f}/75; TP={m['tp']} FP={m['fp']} FN={m['fn']}; precision={100*m['precision']:.4f}%; recall={100*m['recall']:.4f}%")
    print('Saved-prediction scoring only; no model inference, speed score, or independent external validation.')

if __name__=='__main__':main()
