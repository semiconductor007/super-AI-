"""Summarize exactly four public full runs, preserving strict mismatches."""
import hashlib
import json
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[1]
def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))
def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()

result = dict(scope='public development data; no hidden/66-video evaluation',runs=[],pairs=[])
for batch in ('full_v001','full_v002_reverse'):
    run = ROOT/'runs'/batch
    state = read(run/'comparison_status.json')
    assert state['status'] == 'complete'
    for arm in ('baseline','async_reference'):
        status = read(run/arm/'run_status.json')
        score = read(run/arm/'score.json')
        assert status['status'] == 'ok' and status['validation']['n_errors'] == 0
        assert status['totals']['frames'] == 2109 and len(status['videos']) == 15
        receipt = next(r for r in state['completed'] if r['arm'] == arm)
        performances = [read(p) for p in sorted((run/arm/'diagnostics').glob('*_performance.json'))]
        assert len(performances) == 15
        result['runs'].append(dict(batch=batch,arm=arm,performance=status['performance'],
            timing=status['timing'],score=score['scores'],per_angle=score['per_angle'],
            counts={k:score['aggregate_event_metrics'][k] for k in ('tp','fp','fn')},
            predictions_sha256=hashlib.sha256((run/arm/'predictions.jsonl').read_bytes()).hexdigest(),
            uncontaminated=receipt['timing_uncontaminated'],
            peak_rss_kib=max(p['process_peak_rss_kib'] for p in performances)
                if all(p.get('process_peak_rss_kib') is not None for p in performances) else None,
            summed_reference_worker_sec=sum(p['table_reference_sec'] for p in performances),
            summed_pipeline_main_sec=sum(p['streaming']['main_advance_sec'] for p in performances)))
    checks = []
    for path in sorted((run/'baseline/diagnostics').glob('*_events.json')):
        old, new = read(path), read(run/'async_reference/diagnostics'/path.name)
        streaming = new['automatic_z']['streaming']
        assert streaming['e07_threads_joined'] and streaming['e07_max_pending'] <= 1
        checks.append(dict(video_id=path.stem.removesuffix('_events'),
            raw_detections_equal=digest(old['raw_detections'])==digest(new['raw_detections']),
            reference_review_equal=digest(old['automatic_z']['reference_review'])==digest(new['automatic_z']['reference_review']),
            reference_frame_equal=old['automatic_z']['reference_frame']==new['automatic_z']['reference_frame'],
            registration_equal=digest(old['automatic_z']['registration'])==digest(new['automatic_z']['registration']),
            final_output_equal=digest(old['ds_unified_v001']['final_output'])==digest(new['ds_unified_v001']['final_output']),
            reference_jobs=streaming['e07_reference_jobs']))
    rows = {r['arm']:r for r in result['runs'] if r['batch'] == batch}
    delta = rows['async_reference']['performance']['infer_sec']-rows['baseline']['performance']['infer_sec']
    result['pairs'].append(dict(batch=batch,checks=checks,wall_delta_sec=delta,
        wall_delta_ms_per_frame=delta*1000/2109,wall_delta_ms_per_video=delta*1000/15,
        memory_delta_mib=(rows['async_reference']['peak_rss_kib']-rows['baseline']['peak_rss_kib'])/1024
            if all(rows[a]['peak_rss_kib'] is not None for a in rows) else None))
result['predictions_all_four_exact'] = len({r['predictions_sha256'] for r in result['runs']})==1
result['new_fps_at_least_55'] = all(r['performance']['infer_fps'] >= 55 for r in result['runs'] if r['arm']=='async_reference')
result['memory_delta_at_most_200mib'] = all(p['memory_delta_mib'] <= 200 for p in result['pairs']) \
    if all(p['memory_delta_mib'] is not None for p in result['pairs']) else None
result['memory_limitation'] = 'Parent performance JSON omits RSS; resource monitor recorded foreign PIDs, not memory peaks. CPU/GPU incremental peak memory was not measured and cannot be marked passed.'
result['all_uncontaminated'] = all(r['uncontaminated'] for r in result['runs'])
result['reference_probe'] = read(ROOT/'analysis/gpu_reference_probe.json')
for arm in ('baseline','async_reference'):
    rows = [r for r in result['runs'] if r['arm'] == arm]
    result[arm+'_median_infer_sec'] = statistics.median(r['performance']['infer_sec'] for r in rows)
result['median_wall_saving_sec'] = result['baseline_median_infer_sec']-result['async_reference_median_infer_sec']
result['prediction_and_speed_gates_pass'] = all(result[k] for k in ('predictions_all_four_exact','new_fps_at_least_55','all_uncontaminated'))
result['strict_final_gates_pass'] = all(result[k] is True for k in ('predictions_all_four_exact','new_fps_at_least_55','memory_delta_at_most_200mib','all_uncontaminated'))
result['numeric_probe_pass'] = result['reference_probe']['rows_exact'] and result['reference_probe']['heats_exact']
result['decision'] = 'speed_output_candidate_memory_unmeasured_not_formally_adopted' if result['prediction_and_speed_gates_pass'] else 'not_adopted'
out = ROOT/'analysis/full_result.json'
if out.exists():
    raise FileExistsError(out)
out.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8',newline='\n')
print(json.dumps({k:v for k,v in result.items() if k not in ('runs','pairs','reference_probe')},ensure_ascii=False))
