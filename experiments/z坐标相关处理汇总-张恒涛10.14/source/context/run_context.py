"""Frozen nearest-five context ablation. Does not load event annotations."""
from pathlib import Path
import sys, json, hashlib, time
from datetime import datetime
from zoneinfo import ZoneInfo

sys.dont_write_bytecode = True
B = Path(__file__).resolve().parents[1]
ROOT = B.parents[1]
PREV = ROOT / 'work/z_miss_20261014'
OLD = ROOT / 'work/z_score_20261014'
UP = ROOT / 'work/z_uplifting_20261014'
sys.path.insert(0, str(UP / 'code'))
from backend import np, torch, load_backend, predict, world_to_old


def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def rows(p): return [json.loads(s) for s in Path(p).read_text().splitlines() if s.strip()]
def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def ref(p): return {'path': str(p), 'sha256': sha(p)}


def dump(p, data):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('x') as f: json.dump(data, f, ensure_ascii=False, indent=2, allow_nan=False)


def frozen_read(obj):
    assert sha(obj['path']) == obj['sha256'], obj['path']
    return read(obj['path'])


def freeze():
    previous = read(PREV / 'protocols/experiment.json')
    source = read(OLD / 'protocols/public_pilot.json')
    receipt = read(PREV / 'runs/extended_receipt.json')
    inputs = {}
    for item in receipt['results']:
        vid = item['video_id']; ext = read(item['path'])
        inputs[vid] = {'extended': ref(Path(item['path'])),
                       'old_window': previous['old_result_hashes'][vid],
                       'official_source': source['sources'][vid]}
        if ext['source'] == 'new_motion_stabilized':
            inputs[vid]['motion'] = ref(PREV / 'runs/motion' / (vid + '.json'))
    protocol = {
        'created_at': now(), 'version': 'nearest-five-context-v1',
        'hypothesis': 'Distant observations inside a fixed time window may include racket contact or wrong points; trim to nearest two observations on each side without creating observations.',
        'arms': ['baseline', 'nearest5', 'protected_additions'],
        'primary_comparison': 'nearest5 vs baseline isolates observation-context selection',
        'secondary_comparison': 'protected_additions vs baseline tests supplementing without deleting any baseline event',
        'new_context': {'radius_seconds_unchanged': .16, 'nearest_observations_before': 2,
                        'nearest_observations_after': 2, 'exact_observation_count': 5,
                        'original_center_must_already_have_supported_window': True,
                        'new_interpolation': False, 'new_smoothing': False, 'new_detector': False},
        'unchanged': {'confidence': .75, 'center_only': True, 'height_band_m': .05,
                      'valley_rule': 'z2<=z1 and z2<z3 and z2<z0 and z2<z4',
                      'xy_bounds_old_world': [0, 1.525, 0, 2.74],
                      'chronological_minimum_frame_gap': 10,
                      'coordinates': 'original unwarped official ball point at selected physical frame',
                      'table_geometry': 'same manual geometry', 'camera_registration': 'same accepted registrations',
                      'unsupported_video': 'v000094 remains unsupported; all ground truth remains in scoring'},
        'protected_additions': {'keep_all_baseline_events': True,
                                'source': 'all nearest5 candidates passing the unchanged height and XY gates',
                                'minimum_absolute_distance_from_every_baseline_event_frames': 10,
                                'minimum_frame_gap_between_new_events': 10,
                                'order': 'chronological, do not pre-NMS short candidates before baseline exclusion',
                                'no_per_video_routing': True},
        'no_parameter_sweep': True, 'no_GT_parsed_by_generator': True,
        'known_development_data': True, 'no_heldout_claim': True,
        'guardrail': 'Recommend only provisional development candidate if it improves the full15 score and retains precision at least as high as baseline. Otherwise retain baseline. No result-driven new arm.',
        'evaluation_files': previous['evaluation_files'], 'inputs': inputs,
        'baseline_scores': ref(PREV / 'analysis/complete_scores.json'),
        'baseline_predictions': ref(PREV / 'runs/predictions/motion_abs_gate.jsonl'),
        'previous_protocol': ref(PREV / 'protocols/experiment.json'),
        'code': ref(Path(__file__)),
        'unchanged_backend_files': [ref(UP / 'code/backend.py'), ref(UP / 'upstream/uplifting/model.py'),
                                    ref(UP / 'weights/official_uplifting_ours.pt')],
        'seed': 20261014, 'torch_threads': 4,
        'no_full_pipeline_speed_score': True,
        'anticipated_risks': ['Five points may be too short for the pretrained network and amplify coordinate/height noise.',
                              'Nearest two observations may already contain racket contact; this is not physical event segmentation.',
                              'Eight prior support-loss misses cannot be addressed because support constraints are unchanged.',
                              'Adding candidates can increase false positives, although original events are protected.']}
    dump(B / 'protocols/context.json', protocol)
    print('frozen', sha(B / 'protocols/context.json'), flush=True)


def select(candidates, protected=None):
    baseline = [] if protected is None else list(protected)
    additions = []; decisions = []
    for c in sorted(candidates, key=lambda x: x['frame_id']):
        if not c['height_pass']: reason = 'height_gate'
        elif not c['table_xy_pass']: reason = 'xy_gate'
        elif baseline and any(abs(c['frame_id']-e['frame_id']) < 10 for e in baseline):
            reason = 'near_protected_baseline'
        elif additions and c['frame_id'] - additions[-1]['frame_id'] < 10: reason = 'suppression10'
        else:
            reason = 'emitted'
            additions.append({k: c[k] for k in ['frame_id', 'x', 'y']})
        decisions.append({'frame_id': c['frame_id'], 'reason': reason})
    return {'events': sorted(baseline + additions, key=lambda e: e['frame_id']),
            'additions': additions, 'decisions': decisions}


def run():
    pp = B / 'protocols/context.json'; p = read(pp)
    assert sha(p['code']['path']) == p['code']['sha256']
    for item in p['unchanged_backend_files']: assert sha(item['path']) == item['sha256']
    frozen_read(p['previous_protocol'])
    assert sha(p['baseline_predictions']['path']) == p['baseline_predictions']['sha256']
    torch.set_num_threads(p['torch_threads']); torch.manual_seed(p['seed'])
    t0 = time.perf_counter(); model, info = load_backend()
    by_arm = {a: [] for a in p['arms']}; results = []; unchanged5 = []
    for vid, item in p['inputs'].items():
        ext = frozen_read(item['extended']); old = frozen_read(item['old_window'])
        src = item['official_source']; meta = src['meta']
        for name in ['track', 'receipt']:
            inp = src['inputs'][name]; assert sha(inp['path']) == inp['sha256']
        detrec = read(src['inputs']['receipt']['path'])
        assert detrec['model_sha256'] == 'a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
        assert detrec['original_detector_sha256'] == '212c050ba2701fc33085eacb532be9a5eb286736a3dc454d0c3b1d391d62bd3b'
        track = rows(src['inputs']['track']['path'])
        baseline = ext['arms']['motion_abs_gate']['events']
        record = {'video_id': vid, 'source': ext['source'], 'candidates': [], 'windows': []}
        if ext['source'] != 'unknown_geometry':
            original = old if ext['source'] == 'same_old_cached_prediction' else ext
            windows = original['windows']; ts = np.asarray(original['source_pts_s'])
            table = old['manual_table_entry'] if ext['source'] == 'same_old_cached_prediction' else ext['table_input']
            warped = {}
            if ext['source'] == 'new_motion_stabilized':
                registration = frozen_read(item['motion'])
                for r in registration['frames']:
                    if r['status'] == 'accepted':
                        f = r['frame_id']; t = track[f]
                        if t['visible'] and t['confidence'] >= .75:
                            warped[f] = (np.asarray(r['H_source_to_reference']) @ np.array([t['x'], t['y'], 1.]))[:2]
            for w in windows:
                c = w['center']
                if w['status'] != 'inferred':
                    record['windows'].append({'center': c, 'status': w['status'], 'original_frames': w['frames'], 'frames': []})
                    continue
                k = w['frames'].index(c); ff = w['frames'][k-2:k+3]
                assert len(ff) == 5 and ff[2] == c and k >= 2
                assert all(track[f]['visible'] and track[f]['confidence'] >= .75 for f in ff)
                assert all(abs(ts[f] - ts[c]) <= .16 + 1e-9 for f in ff)
                xy = np.asarray([warped[f] if warped else [track[f]['x'], track[f]['y']] for f in ff])
                pos, _ = predict(model, xy, ts[ff], np.asarray(table['table_xy_px']),
                                 resolution=(meta['width'], meta['height']), visibility=table['visibility'])
                xyz = world_to_old(pos); z = xyz[:, 2] - .02
                valley = bool(z[2] <= z[1] and z[2] < z[3] and z[2] < z[0] and z[2] < z[4])
                rec = {'center': c, 'status': 'inferred', 'original_frames': w['frames'], 'frames': ff,
                       'input_xy': xy.tolist(), 'input_pts_s': ts[ff].tolist(), 'old_world_m': xyz.tolist(),
                       'z_bottom_m': z.tolist(), 'center_is_valley': valley}
                if len(w['frames']) == 5:
                    error = float(np.max(np.abs(xyz - np.asarray(w['old_world_m']))))
                    assert error <= 1e-6, (vid, c, error)
                    unchanged5.append({'video_id': vid, 'center': c, 'max_abs_world_difference_m': error})
                record['windows'].append(rec)
                if valley:
                    record['candidates'].append({'frame_id': c, 'x': track[c]['x'], 'y': track[c]['y'],
                                                'z_bottom_m': float(z[2]), 'old_xyz_m': xyz[2].tolist(),
                                                'height_pass': bool(abs(z[2]) <= .05),
                                                'table_xy_pass': bool(0 <= xyz[2,0] <= 1.525 and 0 <= xyz[2,1] <= 2.74),
                                                'evidence_frames': ff})
        assert select(ext['candidates'])['events'] == baseline
        record['arms'] = {'baseline': {'events': baseline},
                          'nearest5': select(record['candidates']),
                          'protected_additions': select(record['candidates'], baseline)}
        for arm, selected in record['arms'].items():
            by_arm[arm].extend({'video_id': vid, **e} for e in selected['events'])
        dest = B / 'runs/videos' / (vid + '.json'); dump(dest, record)
        result = {'video_id': vid, **ref(dest),
                  'inferred_windows': sum(w['status'] == 'inferred' for w in record['windows']),
                  'event_counts': {a: len(s['events']) for a, s in record['arms'].items()}}
        results.append(result); print(json.dumps(result, ensure_ascii=False), flush=True)
    assert by_arm['baseline'] == rows(p['baseline_predictions']['path'])
    prediction_files = {}
    for arm, events in by_arm.items():
        path = B / 'runs/predictions' / (arm + '.jsonl'); path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as f:
            for e in events: f.write(json.dumps(e) + '\n')
        prediction_files[arm] = {**ref(path), 'n': len(events)}
    dump(B / 'runs/receipt.json', {'status': 'complete', 'created_at': now(), 'protocol_sha256': sha(pp),
                                  'results': results, 'prediction_files': prediction_files,
                                  'same_five_input_invariance_checks': unchanged5,
                                  'GT_parsed': False, 'model_info': info,
                                  'elapsed_seconds': time.perf_counter() - t0,
                                  'timing_scope': 'cached official tracks; excludes ball inference, registration and manual table annotation'})
    print('complete', flush=True)


if __name__ == '__main__':
    {'freeze': freeze, 'run': run}[sys.argv[1]]()
