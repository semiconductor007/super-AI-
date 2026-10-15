"""Compare completed v004/v005 runs; floats and decisions reported separately."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path
from frozen_scorer import evaluate


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x): p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2)+'\n').encode())
def events(p): return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]


def delta(x,y):
    if isinstance(x,list):
        if not isinstance(y,list) or len(x)!=len(y):return None
        values=[delta(a,b) for a,b in zip(x,y)]
        return None if any(v is None for v in values) else max(values or [0.])
    return abs(x-y)


def reference_decisions(z):
    return [dict(frame_id=r['frame_id'],visibility=r['visibility'],
                 usable=r['geometry']['usable'],reason=r['geometry']['reason']) for r in z['reference_review']]


def window_decisions(z):
    return [{k:r[k] for k in ['center','frames','status','center_is_valley'] if k in r} for r in z['windows']]


def registration_decisions(z):
    return [{k:r[k] for k in ['frame_id','status','reason','gates'] if k in r} for r in z['registration']]


def candidate_decisions(z):
    return [{k:r[k] for k in ['frame_id','x','y','height_pass','xy_pass']} for r in z['candidates']]


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    e=a.workspace/'experiments/20261015_z_auto_trial';run=e/'runs'/a.run_id
    state=read(run/'batch_status.json');assert state['full_inference_runs_completed']==5
    for version,digest in state['source_manifests'].items():
        v=e/'versions'/version
        assert hashlib.sha256((v/'source_manifest.json').read_bytes()).hexdigest()==digest
        for rel,expected in read(v/'source_manifest.json')['sources'].items():
            assert hashlib.sha256((v/rel).read_bytes()).hexdigest()==expected,rel
    data=a.workspace/'participant/pingpang/public_data';names=['Current2D','Old_A','New_A','New_B','Old_B']
    result=dict(scope='Complete public-development inference; no hidden generalization claim',
                training_runs=0,full_inference_runs=5,scores={},timings={},comparisons={},checks_passed=True)
    predictions={n:events(run/n/'predictions.jsonl') for n in names}
    for name in names:
        status=read(run/name/'run_status.json')
        assert status['status']=='ok' and len(status['videos'])==15 and status['totals']['frames']==2109
        assert all(r['status']=='ok' for r in status['videos']) and status['validation']['n_errors']==0
        score=evaluate(data/'manifest.json',data/'gt_public.jsonl',run/name/'predictions.jsonl',run/name/'run_status.json')
        assert score['scores']==read(run/name/'score.json')['scores']
        result['scores'][name]=score['scores'];result['timings'][name]=dict(timing=status['timing'],performance=status['performance'])
    for name in ['Old_B','New_A','New_B']:
        rows=[];passed=predictions[name]==predictions['Old_A']
        for path in sorted((run/'Old_A/diagnostics').glob('*_events.json')):
            old=read(path);new=read(run/name/'diagnostics'/path.name);control=read(run/'Current2D/diagnostics'/path.name)
            x,y=old['automatic_z'],new['automatic_z']
            checks=dict(raw_exact=old['raw_detections']==new['raw_detections']==control['raw_detections'],
                reference_decisions_exact=reference_decisions(x)==reference_decisions(y) and x['reference_frame']==y['reference_frame'],
                parent_exact=x['current_2d']==y['current_2d'],registration_decisions_exact=registration_decisions(x)==registration_decisions(y),
                window_decisions_exact=window_decisions(x)==window_decisions(y),candidate_decisions_exact=candidate_decisions(x)==candidate_decisions(y),
                z_events_exact=x['events']==y['events'],fused_exact=x['fused']==y['fused'])
            floats=dict(reference_review_exact=x['reference_review']==y['reference_review'],
                registration_exact=x['registration']==y['registration'],windows_exact=x['windows']==y['windows'],
                reference_max_component_delta_px=max([delta(a['keypoints_xy'],b['keypoints_xy']) or 0. for a,b in zip(x['reference_review'],y['reference_review'])] or [0.]))
            if name.startswith('New'):
                stream=y['streaming']
                checks['bounded_and_joined']=stream.get('maximum_pending',0)<=16 and stream.get('maximum_live_threads',0)<=8 and stream.get('worker_threads_joined',True)
            passed=passed and all(checks.values())
            rows.append(dict(video_id=path.stem.removesuffix('_events'),checks=checks,floats=floats))
        assert len(rows)==15
        result['comparisons'][name]=dict(all_decisions_and_predictions_exact=passed,videos=rows)
        result['checks_passed']=result['checks_passed'] and passed
    old=[result['timings'][n]['timing']['infer_sec'] for n in ['Old_A','Old_B']]
    new=[result['timings'][n]['timing']['infer_sec'] for n in ['New_A','New_B']]
    result['speed']=dict(old_infer_seconds=old,new_infer_seconds=new,old_median=statistics.median(old),new_median=statistics.median(new),
        median_seconds_saved=statistics.median(old)-statistics.median(new),both_new_faster=max(new)<min(old),
        confidence='Two repeats only; no confidence interval')
    result['streaming']={}
    for name in ['New_A','New_B']:
        rows=[read(p) for p in (run/name/'diagnostics').glob('*_performance.json')];assert len(rows)==15
        result['streaming'][name]=dict(
            finish_wait_sec=sum(r['streaming'].get('finish_wait_sec',0.) for r in rows),
            worker_sum_sec=sum(r['streaming'].get('worker_sum_sec',0.) for r in rows),
            main_advance_sec=sum(r['streaming'].get('main_advance_sec',0.) for r in rows),
            table_reference_sec=sum(r.get('table_reference_sec',0.) for r in rows),
            process_peak_rss_kib=max([r.get('process_peak_rss_kib') or 0 for r in rows]),
            warning='Worker sum and registration lifetime overlap other work; not additive wall seconds')
    result['decision']='Inspect differences before adoption' if not result['checks_passed'] else ('Faster candidate only; no automatic baseline change' if result['speed']['both_new_faster'] else 'No unambiguous speed improvement; keep v004')
    dump(run/'verified_comparison.json',result)
    print(json.dumps(dict(checks_passed=result['checks_passed'],speed=result['speed'],scores=result['scores'],decision=result['decision']),indent=2))
    if not result['checks_passed']:raise SystemExit(2)


if __name__=='__main__':main()
