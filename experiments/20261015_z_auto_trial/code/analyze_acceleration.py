"""Verify complete old/new runs and compare speed without tuning event rules."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path
from frozen_scorer import evaluate


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p, x): p.write_bytes((json.dumps(x, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
def events(p): return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    e = a.workspace/'experiments/20261015_z_auto_trial'
    run = e/'runs'/a.run_id
    state = read(run/'batch_status.json')
    assert state['status']=='ok' and state['full_inference_runs_completed']==5
    for v, digest in state['source_manifests'].items():
        version = e/'versions'/v
        assert hashlib.sha256((version/'source_manifest.json').read_bytes()).hexdigest()==digest
        for rel, expected in read(version/'source_manifest.json')['sources'].items():
            assert hashlib.sha256((version/rel).read_bytes()).hexdigest()==expected, rel
    assert read(run/'cuda_numeric_check.json')['status']=='ok'
    arms = ['Current2D', 'Old_A', 'New_A', 'New_B', 'Old_B']
    data = a.workspace/'participant/pingpang/public_data'
    summary = dict(scope='Public development complete benchmark; not independent or hidden validation',
                   run_id=a.run_id, training_runs=0, full_inference_runs=5, scores={}, timings={}, videos=[])
    output = {name: events(run/name/'predictions.jsonl') for name in arms}
    for name in arms:
        status = read(run/name/'run_status.json')
        assert status['status']=='ok' and len(status['videos'])==15
        assert sum(v['frames'] for v in status['videos'])==2109
        assert all(v['status']=='ok' for v in status['videos']) and status['validation']['n_errors']==0
        score = evaluate(data/'manifest.json', data/'gt_public.jsonl', run/name/'predictions.jsonl', run/name/'run_status.json')
        assert score['scores']==read(run/name/'score.json')['scores']
        summary['scores'][name]=score['scores']
        summary['timings'][name]=dict(timing=status['timing'], performance=status['performance'])
        if name!='Current2D':
            assert output[name]==output['Old_A'], name+' changed predictions'
    for f in sorted((run/'Old_A/diagnostics').glob('*_events.json')):
        vid = f.stem.removesuffix('_events')
        d = read(f)
        z = d['automatic_z']
        raw = d['raw_detections']
        old_repeat = read(run/'Old_B/diagnostics'/f.name)
        control = read(run/'Current2D/diagnostics'/f.name)
        assert raw == old_repeat['raw_detections'] == control['raw_detections'], vid+' reference raw drift'
        reference = z['reference_frame']
        requested = {r['observed_frame_id'] for r in raw if not r['center_is_padding']
                     and r['detection'] is not None and r['detection']['conf']>=.75}|{reference}
        for name in ['New_A', 'New_B']:
            candidate = read(run/name/'diagnostics'/f.name)
            nz = candidate['automatic_z']
            assert raw==candidate['raw_detections'], vid+' candidate raw drift'
            assert z['reference_review']==nz['reference_review'], vid+' reference prediction drift'
            assert z['current_2d']==nz['current_2d'], vid+' parent events drift'
            assert z['windows']==nz['windows'], vid+' model input/output drift'
            assert z['candidates']==nz['candidates'] and z['events']==nz['events']
            assert z['fused']==nz['fused'], vid+' fused drift'
            assert nz['registration']==[r for r in z['registration'] if r['frame_id'] in requested], vid+' registration drift'
        summary['videos'].append(dict(video_id=vid, detector_exact=True, reference_exact=True,
                                      kept_registration_exact=True, model_windows_exact=True, events_exact=True))
    assert len(summary['videos'])==15
    old_seconds = [summary['timings'][n]['timing']['infer_sec'] for n in ['Old_A', 'Old_B']]
    new_seconds = [summary['timings'][n]['timing']['infer_sec'] for n in ['New_A', 'New_B']]
    summary['speed_comparison']=dict(order='Current2D, Old_A, New_A, New_B, Old_B',
        old_infer_seconds=old_seconds, new_infer_seconds=new_seconds,
        old_median_seconds=statistics.median(old_seconds), new_median_seconds=statistics.median(new_seconds),
        median_seconds_saved=statistics.median(old_seconds)-statistics.median(new_seconds),
        new_faster_in_both_passes=max(new_seconds)<min(old_seconds),
        candidate_outperforms_2d_in_both_passes=all(summary['scores'][n]['total_out_of_100']>
            summary['scores']['Current2D']['total_out_of_100'] for n in ['New_A', 'New_B']),
        statistical_confidence='Two passes per fusion version only; no confidence interval claimed')
    stage_totals = {}
    for name in ['New_A', 'New_B']:
        rows = [read(p) for p in (run/name/'diagnostics').glob('*_performance.json')]
        assert len(rows)==15
        keys = {k for row in rows for k, value in row.items() if k.endswith('_sec') and isinstance(value, (float, int))}
        stage_totals[name]={k:sum(row.get(k, 0.) for row in rows) for k in sorted(keys)}
    summary['new_stage_wall_seconds']=stage_totals
    summary['default_entry_changed']=False
    summary['adoption_is_not_automatic']=True
    dump(run/'verified_comparison.json', summary)
    print(json.dumps(dict(scores=summary['scores'], speed=summary['speed_comparison'], stages=stage_totals), indent=2))


if __name__=='__main__': main()
