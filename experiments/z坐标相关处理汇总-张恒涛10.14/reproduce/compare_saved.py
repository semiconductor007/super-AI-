#!/usr/bin/env python3
"""Replay 13 saved arms with the original frozen scorer (Python standard library only).

Run from any directory: python3 /path/to/reproduce/compare_saved.py
Optional: --output /tmp/compare_receipt.json (existing outputs are never replaced).
The four height arms have their own unchanged height/recompute.py entry point.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
TOLERANCE = 1e-10  # Original endpoint replay tolerance; other arms use 1e-12.

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def check_equal(actual, expected, where='root'):
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and actual.keys() == expected.keys(), (where, 'dictionary keys differ')
        for key, value in expected.items(): check_equal(actual[key], value, where + '.' + key)
    elif isinstance(expected, list):
        assert isinstance(actual, list) and len(actual) == len(expected), (where, 'list length differs')
        for index, (a, e) in enumerate(zip(actual, expected)): check_equal(a, e, f'{where}[{index}]')
    elif isinstance(expected, float):
        assert isinstance(actual, (float, int)) and math.isclose(actual, expected, rel_tol=0, abs_tol=TOLERANCE), (where, actual, expected)
    else:
        assert actual == expected, (where, actual, expected)

def quantile(values, q):
    if not values: return None
    v = sorted(values)
    p = (len(v) - 1) * q
    i = int(p)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (p - i)

def errors(records):
    ds = [r['distance_px'] for r in records]
    n = len(ds)
    return {'n': n, 'mean_px': sum(ds) / n if n else None,
            'median_px': quantile(ds, .5), 'p90_px': quantile(ds, .9), 'p95_px': quantile(ds, .95),
            'max_px': max(ds) if n else None,
            'mean_abs_x_px': sum(abs(r['dx']) for r in records) / n if n else None,
            'mean_abs_y_px': sum(abs(r['dy']) for r in records) / n if n else None,
            'signed_bias_x_px': sum(r['dx'] for r in records) / n if n else None,
            'signed_bias_y_px': sum(r['dy'] for r in records) / n if n else None,
            'within_px': {str(t): {'count': sum(d <= t for d in ds), 'fraction': sum(d <= t for d in ds) / n if n else None} for t in (10, 20, 50)}}

def full_report(pred, gt, manifest, scorer):
    videos = []
    for meta in manifest['videos']:
        vid = meta['video_id']
        videos.append({'video_id': vid, 'angle': meta['angle'], **scorer.score_events(pred.get(vid, []), gt.get(vid, []))})

    def agg(selected):
        n = {k: sum(r[k] for r in selected) for k in ('tp', 'fp', 'fn', 'predictions', 'valid_gt', 'ignored_gt', 'ignored_predictions')}
        return {**n, **scorer.prf(n['tp'], n['fp'], n['fn'])}

    angles = [{'angle': a, 'n_videos': sum(m['angle'] == a for m in manifest['videos']),
               **agg([v for v in videos if v['angle'] == a])} for a in scorer.ANGLES]
    return {'aggregate_event_metrics': agg(videos), 'per_angle': angles, 'per_video': videos,
            'accuracy_out_of_75': sum(25 * a['f1'] for a in angles), 'performance_out_of_25': None, 'total_out_of_100': None}

def fixed_coordinates(pred, gt, by_id, expected_n):
    # Rebuild correspondence by time alone. Coordinates never select pairs.
    all_predictions = sorted((p for items in pred.values() for p in items), key=lambda p: p['_line'])
    records = []
    for p in all_predictions:
        near = [g for g in gt.get(p['video_id'], []) if g['valid'] and abs(p['frame_id'] - g['frame_id']) <= 1]
        assert len(near) <= 1, 'Temporal pair ambiguity; do not silently reassign'
        if not near: continue
        g = near[0]
        dx, dy = p['x'] - g['x'], p['y'] - g['y']
        records.append({'prediction_line': p['_line'], 'video_id': p['video_id'], 'prediction_frame': p['frame_id'],
                        'gt_line': g['_line'], 'gt_frame': g['frame_id'], 'signed_frame_error': p['frame_id'] - g['frame_id'],
                        'gt_x': g['x'], 'gt_y': g['y'], 'prediction_x': p['x'], 'prediction_y': p['y'],
                        'dx': dx, 'dy': dy, 'distance_px': math.hypot(dx, dy), 'angle': by_id[p['video_id']]['angle']})
    assert len(records) == expected_n
    assert len({r['gt_line'] for r in records}) == expected_n, 'GT competition unexpected'
    return {'all_fixed_time_pairs': errors(records),
            'same_physical_frame_pairs': errors([r for r in records if r['signed_frame_error'] == 0]),
            'per_angle': {a: errors([r for r in records if r['angle'] == a]) for a in sorted({m['angle'] for m in by_id.values()})},
            'per_video': {v: errors([r for r in records if r['video_id'] == v]) for v in sorted(by_id)},
            'records': records}


def main():
    global TOLERANCE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, help='Optional new receipt file; fails if it already exists')
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        raise FileExistsError('Receipt exists: choose another --output path: '+str(args.output))
    reference = read(HERE / 'references.json')
    for name, info in reference['evaluation_inputs'].items():
        assert sha(HERE / info['path']) == info['sha256'], ('Evaluation input changed', name)
    scorer_path = HERE / reference['evaluation_inputs']['frozen_scorer.py']['path']
    spec = importlib.util.spec_from_file_location('handoff_frozen_scorer', scorer_path)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    manifest = read(HERE / reference['evaluation_inputs']['manifest.json']['path'])
    by_id = {row['video_id']: row for row in manifest['videos']}
    assert len(by_id) == 15
    gt = scorer.load_events(HERE / reference['evaluation_inputs']['gt_public.jsonl']['path'], by_id, ground_truth=True)
    result = {'status':'passed','scope':reference['scope'],'standard_library_only':True,
              'videos':len(by_id),'valid_gt':sum(g['valid'] for rows in gt.values() for g in rows),
              'model_inference_performed':False,'performance_out_of_25':None,'total_out_of_100':None,
              'recompute_code_sha256':sha(__file__),'references_sha256':sha(HERE/'references.json'),
              'arms':{}}
    endpoint_outputs = {}
    for name, expected in reference['arms'].items():
        TOLERANCE = 1e-10 if expected['group'] == 'endpoint' else 1e-12
        path = HERE / expected['prediction']['path']
        assert sha(path) == expected['prediction']['sha256'], ('Saved prediction changed', name)
        pred = scorer.load_events(path, by_id)
        computed = full_report(pred, gt, manifest, scorer)
        check_equal(computed, expected['full15'], name+'.full15')
        entry = {'full15_including_per_video_matches_reproduced':True,
                 'absolute_float_tolerance':TOLERANCE,'prediction_path':expected['prediction']['path'],
                 'accuracy_out_of_75':computed['accuracy_out_of_75'],
                 'aggregate_event_metrics':computed['aggregate_event_metrics']}
        if expected['group'] == 'endpoint':
            stream = expected['stream']; arm = expected['arm']
            frozen = reference['endpoint_streams'][stream]
            ordered = sorted((p for rows in pred.values() for p in rows), key=lambda p:p['_line'])
            assert [[p['video_id'], p['frame_id']] for p in ordered] == frozen['frozen_prediction_keys'], name
            coords = fixed_coordinates(pred, gt, by_id, frozen['expected_fixed_pairs'])
            check_equal(coords, expected['coordinates'], name+'.coordinates')
            # Compare temporal correspondence to its separately frozen source, not position-selected matches.
            temporal = [{k:r[k] for k in frozen['valid_time_pairs'][0]} for r in coords['records']]
            check_equal(temporal, frozen['valid_time_pairs'], name+'.frozen_time_pairs')
            assert computed['aggregate_event_metrics']['tp'] == coords['all_fixed_time_pairs']['within_px']['50']['count']
            endpoint_outputs.setdefault(stream,{})[arm] = {(p['video_id'],p['frame_id']):(p['x'],p['y']) for p in ordered}
            entry['fixed_pair_errors_and_records_reproduced'] = True
            entry['fixed_time_pairs'] = coords['all_fixed_time_pairs']
        result['arms'][name] = entry
    for arm, values in endpoint_outputs['baseline'].items():
        for key, xy in values.items():
            assert xy == endpoint_outputs['protected_additions'][arm][key], (arm,key)
    result['endpoint_shared_68_events_consistent_across_streams'] = True
    if args.output is not None:
        args.output.parent.mkdir(parents=True,exist_ok=True)
        with args.output.open('x',encoding='utf-8') as handle:
            json.dump(result,handle,ensure_ascii=False,indent=2,allow_nan=False)
            handle.write('\n')
    print('PASS: 13 saved arms; all 15-video matches, angle metrics and /75 scores reproduced.')
    print('PASS: 6 endpoint arms; fixed temporal pairs, all coordinate records and shared 68 events reproduced.')
    for name, item in result['arms'].items():
        m=item['aggregate_event_metrics']
        print(f"{name}: {item['accuracy_out_of_75']:.8f}/75; TP={m['tp']} FP={m['fp']} FN={m['fn']}")
    print('Saved-prediction scoring only; no new model inference, speed score or external validation.')
    if args.output is not None:
        print('Receipt:',args.output)

if __name__ == '__main__':
    main()
