"""Score verified completed GPU outputs and compare candidate/cache identities."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def dump(p,d):
    with p.open('x',encoding='utf8') as f:json.dump(d,f,ensure_ascii=False,indent=2);f.write('\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code-root',type=Path,required=True)
    ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id
    receipt=load(exp/f'analysis/result_receipt_{a.run_id}.json')
    for rel,row in receipt['files'].items():
        if sha(exp/rel)!=row['sha256']:raise ValueError(f'Received evidence differs: {rel}')
    batch=load(run/'batch_status.json');assert batch['status']=='ok' and batch['full_inference_runs_completed']==2
    scorer=a.code_root/'experiments/blurball_20260929/code/scoring/score.py'
    assert sha(scorer)==load(exp/'protocol.json')['data']['scorer_sha256']
    spec=importlib.util.spec_from_file_location('score',scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    public=exp/'versions/v001/participant/pingpang/public_data'
    reports={};raw={};cache_equal={}
    for arm in ('B0','E06_v001'):
        folder=run/arm
        reports[arm]=sc.evaluate(public/'manifest.json',public/'gt_public.jsonl',folder/'predictions.jsonl',folder/'run_status.json')
        assert reports[arm]['performance']['complete_run_verified']
        dump(folder/'public_score.json',reports[arm]);raw[arm]=rows(folder/'predictions.jsonl')
        cached=rows(exp/f'runs/fixed_v001/{arm}/predictions.jsonl')
        cache_equal[arm]=dict(exact=raw[arm]==cached,full_predictions=len(raw[arm]),cache_predictions=len(cached))
    diags={};bound_counts={};b0_counts={}
    for m in load(public/'manifest.json')['videos']:
        vid=m['video_id'];d=load(run/f'E06_v001/diagnostics/{vid}_events.json');diags[vid]=d
        b0_counts[vid]=len([p for p in raw['B0'] if p['video_id']==vid])
        bound_counts[vid]=dict(baseline_buffered=d['baseline_events'],selected=d['selected_events'],
                              prior_reason=d['prior']['reason'])
        # Internal buffered baseline retains exact inherited coordinates. The
        # separate fresh engines may still have floating-point differences.
        selected=[dict(video_id=vid,**p['event']) for p in d['decisions'] if p['kept']]
        assert selected==[p for p in raw['E06_v001'] if p['video_id']==vid]
    comparison=dict(scope='full GPU official Python runner, public15 reused development set',
        reports={arm:dict(aggregate=r['aggregate_event_metrics'],scores=r['scores'],performance=r['performance'])
                 for arm,r in reports.items()},cache_output_equal=cache_equal,
        baseline_separate_engine_event_counts=b0_counts,candidate_event_counts=bound_counts,
        accuracy_delta=reports['E06_v001']['scores']['accuracy_out_of_75']-reports['B0']['scores']['accuracy_out_of_75'],
        total_delta=reports['E06_v001']['scores']['total_out_of_100']-reports['B0']['scores']['total_out_of_100'],
        training_runs=0,full_inference_runs=2,processing_frames_total=4218,
        independent_validation=False,default_adopted=False,receipt_sha256=sha(exp/f'analysis/result_receipt_{a.run_id}.json'))
    dump(run/'comparison_full.json',comparison)
    print(json.dumps(comparison,ensure_ascii=False))


if __name__=='__main__':main()
