"""Post-run audit: preserve the failed exact-float gate, quantify real repeats.

No tolerances or event rules are changed. Reports categorical and floating
comparisons separately, and retains the original batch failure status.
"""
import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from frozen_scorer import evaluate


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p, x): p.write_bytes((json.dumps(x, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))
def events(p): return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]


def delta(a, b):
    if isinstance(a, list):
        assert isinstance(b, list) and len(a)==len(b)
        return max([delta(x, y) for x, y in zip(a, b)] or [0.])
    assert math.isfinite(a) and math.isfinite(b)
    return abs(a-b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    e = a.workspace/'experiments/20261015_z_auto_trial'
    run = e/'runs'/a.run_id
    out = e/'analysis'/f'{a.run_id}_output_audit.json'
    assert not out.exists()
    state = read(run/'batch_status.json')
    assert state['status']=='failed' and state['full_inference_runs_completed']==5
    assert state['error']=='AssertionError: Full comparison or same-flow check failed'
    identity = read(run/'received_identity.json')
    for rel, digest in identity['files'].items():
        assert hashlib.sha256((e/rel).read_bytes()).hexdigest()==digest, rel
    for version, digest in state['source_manifests'].items():
        path = e/'versions'/version
        assert hashlib.sha256((path/'source_manifest.json').read_bytes()).hexdigest()==digest
        for rel, expected in read(path/'source_manifest.json')['sources'].items():
            assert hashlib.sha256((path/rel).read_bytes()).hexdigest()==expected, rel
    assert read(run/'cuda_numeric_check.json')['status']=='ok'
    data = a.workspace/'participant/pingpang/public_data'
    names = ['Current2D', 'Old_A', 'New_A', 'New_B', 'Old_B']
    predictions = {n: events(run/n/'predictions.jsonl') for n in names}
    result = dict(scope='Public development complete inference; no hidden/generalization claim',
                  original_strict_batch_status=state['status'], original_failure=state['error'],
                  strict_float_reproducibility_passed=False, training_runs=0, full_inference_runs=5,
                  scores={}, timings={}, comparisons={}, verified_raw_files=len(identity['files']),
                  no_event_threshold_or_scoring_rule_changed=True, default_entry_changed=False)
    for name in names:
        status = read(run/name/'run_status.json')
        assert status['status']=='ok' and status['totals']['ok']==15 and status['totals']['frames']==2109
        assert status['validation']['n_errors']==0 and status['validation']['n_warnings']==0
        score = evaluate(data/'manifest.json', data/'gt_public.jsonl', run/name/'predictions.jsonl', run/name/'run_status.json')
        stored = read(run/name/'score.json')
        assert score['scores']==stored['scores'] and score['aggregate_event_metrics']==stored['aggregate_event_metrics']
        result['scores'][name]=score['scores']
        result['timings'][name]=dict(timing=status['timing'], performance=status['performance'])
        if name!='Current2D': assert predictions[name]==predictions['Old_A'], name+' final predictions changed'
    for name in ['Old_B', 'New_A', 'New_B']:
        rows = []
        for f in sorted((run/'Old_A/diagnostics').glob('*_events.json')):
            vid = f.stem.removesuffix('_events')
            base, other, control = [read(p) for p in [f, run/name/'diagnostics'/f.name, run/'Current2D/diagnostics'/f.name]]
            raw = base['raw_detections']
            assert raw==other['raw_detections']==control['raw_detections'], vid+' raw detections changed'
            x, y = base['automatic_z'], other['automatic_z']
            assert x['current_2d']==y['current_2d'], vid+' 2D parent changed'
            assert x['events']==y['events'] and x['fused']==y['fused'], vid+' final events changed'
            assert [r['frame_id'] for r in x['reference_review']]==[r['frame_id'] for r in y['reference_review']]
            assert [r['visibility'] for r in x['reference_review']]==[r['visibility'] for r in y['reference_review']]
            assert [r['geometry']['usable'] for r in x['reference_review']]==[r['geometry']['usable'] for r in y['reference_review']]
            assert x['reference_frame']==y['reference_frame']
            def support(z): return [(r['center'], r['frames'], r['status']) for r in z['windows']]
            assert support(x)==support(y), vid+' window membership changed'
            reference = x['reference_frame']
            expected = {r['observed_frame_id'] for r in raw if not r['center_is_padding'] and r['detection'] is not None and r['detection']['conf']>=.75}|{reference}
            regs = x['registration'] if name=='Old_B' else [r for r in x['registration'] if r['frame_id'] in expected]
            assert [(r['frame_id'], r['status'], r['reason']) for r in regs]==[(r['frame_id'], r['status'], r['reason']) for r in y['registration']], vid+' registration decisions changed'
            matrices = [delta(r['H_source_to_reference'], s['H_source_to_reference']) for r, s in zip(regs, y['registration']) if 'H_source_to_reference' in r]
            positions = [delta(r['old_world_m'], s['old_world_m']) for r, s in zip(x['windows'], y['windows']) if r['status']=='inferred']
            selected_delta = 0.
            if reference is not None:
                u = next(r for r in x['reference_review'] if r['frame_id']==reference)
                v = next(r for r in y['reference_review'] if r['frame_id']==reference)
                selected_delta = delta(u['keypoints_xy'], v['keypoints_xy'])
            candidate_key = lambda z: [(r['frame_id'], r['x'], r['y'], r['height_pass'], r['xy_pass']) for r in z['candidates']]
            rows.append(dict(video_id=vid, raw_detections_exact=True, reference_choice_and_visibility_exact=True,
                reference_floats_exact=x['reference_review']==y['reference_review'],
                reference_max_component_delta_px=max([delta(r['keypoints_xy'], s['keypoints_xy']) for r, s in zip(x['reference_review'], y['reference_review'])] or [0.]),
                selected_reference_max_component_delta_px=selected_delta,
                peak_max_delta=max([delta(r['raw_peak'], s['raw_peak']) for r, s in zip(x['reference_review'], y['reference_review'])] or [0.]),
                registration_decisions_exact=True, registration_matrices_exact=all(d==0 for d in matrices),
                registration_matrix_max_delta=max(matrices or [0.]),
                window_membership_exact=True, z_world_max_component_delta_m=max(positions or [0.]),
                candidate_gate_decisions_exact=candidate_key(x)==candidate_key(y),
                z_events_exact=True, fused_predictions_exact=True))
        assert len(rows)==15
        result['comparisons'][name]=dict(videos=rows,
            floating_reference_differences=sum(not r['reference_floats_exact'] for r in rows),
            max_reference_component_delta_px=max(r['reference_max_component_delta_px'] for r in rows),
            max_selected_reference_component_delta_px=max(r['selected_reference_max_component_delta_px'] for r in rows),
            max_z_world_component_delta_m=max(r['z_world_max_component_delta_m'] for r in rows),
            all_candidate_gate_decisions_exact=all(r['candidate_gate_decisions_exact'] for r in rows),
            all_final_predictions_exact=True)
    old = [result['timings'][n]['timing']['infer_sec'] for n in ['Old_A', 'Old_B']]
    new = [result['timings'][n]['timing']['infer_sec'] for n in ['New_A', 'New_B']]
    result['speed']=dict(old_seconds=old, new_seconds=new, old_median=statistics.median(old), new_median=statistics.median(new),
        median_seconds_saved=statistics.median(old)-statistics.median(new),
        median_time_reduction_fraction=1-statistics.median(new)/statistics.median(old),
        new_faster_than_both_old_passes=max(new)<min(old),
        vs_2d_total_gains=[result['scores'][n]['total_out_of_100']-result['scores']['Current2D']['total_out_of_100'] for n in ['New_A','New_B']],
        two_repeats_only_no_confidence_interval=True)
    result['stage_wall_seconds']={}
    for name in ['New_A', 'New_B']:
        rows = [read(p) for p in (run/name/'diagnostics').glob('*_performance.json')]
        assert len(rows)==15
        keys = {k for row in rows for k in row if k.endswith('_sec')}
        result['stage_wall_seconds'][name]={k:sum(r.get(k,0.) for r in rows) for k in sorted(keys)}
    result['conclusion']='Output preservation and speed improvement observed; exact intermediate float gate failed and remains recorded; keep 2D reference and v004 candidate, no automatic baseline replacement'
    dump(out, result)
    print(json.dumps(dict(scores=result['scores'], speed=result['speed'],
        comparisons={n:{k:v for k,v in r.items() if k!='videos'} for n,r in result['comparisons'].items()},
        stages=result['stage_wall_seconds']), ensure_ascii=False, indent=2))


if __name__=='__main__': main()
