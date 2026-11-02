"""One sealed six-arm cached study; no model, video decoding, or server calls."""
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import argparse
import ctypes
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import time
import traceback

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
REUSE = ROOT / 'experiments/20261103_annotation_reuse'
FOUND = ROOT / 'experiments/20261102_research_foundation'
RELEASE = ROOT / 'experiments/20261102_close_contact_release'
NEW_FILTER = HERE / 'versions/static_pts_v001/participant/pingpang/participant/static_pts_v001/filter.py'
OLD_FILTER = ROOT / 'experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant/static_revisit_v001/filter.py'
ID = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')


def load(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def memory():
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
            'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
            'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
    info = Counters(); info.cb = ctypes.sizeof(info)
    current = ctypes.windll.kernel32.GetCurrentProcess; current.restype = wintypes.HANDLE
    get = ctypes.windll.psapi.GetProcessMemoryInfo
    get.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    if not get(current(), ctypes.byref(info), info.cb):
        raise OSError('Cannot measure local memory')
    return {'working_set_bytes': info.WorkingSetSize, 'peak_working_set_bytes': info.PeakWorkingSetSize}


def prepare(checks_path):
    protocol_path = HERE / 'analysis/static_protocol_v001.json'
    policy = load(protocol_path)
    previous = load(RELEASE / 'analysis/protocol_v003.json')
    prepared = load(REUSE / 'runs/reuse_prepare_v001/seal.json')
    scores = load(REUSE / 'runs/reuse_evaluation_v001/report.json')
    sources = {name: previous['sources'][name] for name in (
        'development', 'protected_ids', 'native_index', 'raw_ball', 'parent_predictions', 'timeline_evaluator')}
    additional = {
        'release_predictions': RELEASE / 'runs/release_v001/predictions.jsonl',
        'timeline': REUSE / 'runs/reuse_prepare_v001/timeline.json',
        'legacy_filter': OLD_FILTER, 'new_filter': NEW_FILTER,
        'method': protocol_path, 'runner': Path(__file__), 'checks': checks_path,
        'P1_reference': REUSE / 'runs/reuse_evaluation_v001/P1/strict.json',
        'release_reference': REUSE / 'runs/reuse_evaluation_v001/conditional_release/strict.json'}
    for name, path in additional.items():
        sources[name] = {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)}
    assert sources['release_predictions']['sha256'] == scores['input_hashes']['conditional_release']
    assert sources['timeline']['sha256'] == prepared['output_sha256']['timeline.json']
    assert sources['legacy_filter']['sha256'] == 'd9531a813d44ec9084593e04dda3b53f1d4eecacceb92d3d858b3672b1a01407'
    assert sources['P1_reference']['sha256'] == scores['output_sha256']['P1/strict.json']
    assert sources['release_reference']['sha256'] == scores['output_sha256']['conditional_release/strict.json']
    for item in sources.values():
        assert sha(ROOT / item['path']) == item['sha256'], item['path']
    checks = load(checks_path)
    assert checks['passed'] is True
    assert checks['filter_sha256'] == sha(NEW_FILTER), 'Checks belong to another implementation'
    old, new = module(OLD_FILTER, 'static_old_prepare'), module(NEW_FILTER, 'static_new_prepare')
    assert old.CONFIG == new.CONFIG == policy['frozen_parameters']
    receipt = {'created_utc': datetime.now(timezone.utc).isoformat(), 'sources': sources,
               'candidate_sha256': sources['new_filter']['sha256'], 'checks_passed': True,
               'actual_predictions_evaluated': False, 'protected_payloads_read': False,
               'model_calls': 0, 'runtime_adoption': False}
    save(HERE / 'analysis/static_execution_v001.json', receipt)
    print(json.dumps({'status': 'sealed_before_real_cache_evaluation', 'sources': len(sources)}))


def rows(path, allowed, warmup=False):
    groups = {vid: [] for vid in allowed}; warmups = 0
    with path.open('rb') as stream:
        for raw in stream:
            if not raw.strip():
                continue
            ids = ID.findall(raw)
            if not ids and warmup and b'"video_id":null' in raw:
                row = json.loads(raw)
                assert row['video_id'] is None and row['detection'] is None
                warmups += 1
                continue
            assert len(ids) == 1 and ids[0].decode('ascii') in allowed, 'ID rejected before parsing'
            vid = ids[0].decode('ascii'); row = json.loads(raw)
            assert row['video_id'] == vid
            groups[vid].append(row)
    assert warmups == int(warmup)
    return groups


def observations(raw, clip):
    assert len(raw) == clip['frame_count']
    out = []
    for i, row in enumerate(raw):
        assert row['input_frame_id'] == i
        assert (row['width'], row['height']) == (clip['width'], clip['height'])
        if i == 0:
            continue
        detection = row['detection']
        if detection is not None:
            assert all(isinstance(detection[k], (int, float)) and math.isfinite(detection[k]) for k in ('x', 'y', 'conf'))
        out.append({'observed_frame_id': i - 1, 'detection': detection, 'center_is_padding': False})
    return out


def evaluate():
    run = HERE / 'runs/static_cache_v001'
    if run.exists():
        raise FileExistsError('Never overwrite an earlier real cache run')
    seal_path = HERE / 'analysis/static_execution_v001.json'; seal = load(seal_path)
    paths = {key: ROOT / spec['path'] for key, spec in seal['sources'].items()}
    for key, path in paths.items():
        assert sha(path) == seal['sources'][key]['sha256'], key
    allowed, protected = set(load(paths['development'])['video_ids']), set(load(paths['protected_ids'])['video_ids'])
    assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
    policy = load(paths['method']); timeline = load(paths['timeline'])
    evaluator = module(paths['timeline_evaluator'], 'static_frozen_evaluator')
    clips = evaluator.validate_timeline(timeline); assert set(clips) == allowed
    native = {c['clip_id']: c for c in load(paths['native_index'])['clips']}; assert set(native) == allowed
    for vid in allowed:
        assert clips[vid]['pts_seconds'] == native[vid]['pts_seconds']
        assert clips[vid]['frame_count'] == native[vid]['frame_count']
        assert clips[vid]['media_sha256'] == native[vid]['media_sha256']
    old, new = module(paths['legacy_filter'], 'static_old'), module(paths['new_filter'], 'static_new')
    assert old.CONFIG == new.CONFIG == policy['frozen_parameters']
    raw = rows(paths['raw_ball'], allowed, True)
    parents = {'P1_799': rows(paths['parent_predictions'], allowed),
               'frozen_release_855': rows(paths['release_predictions'], allowed)}
    obs = {vid: observations(raw[vid], native[vid]) for vid in sorted(allowed)}
    native_parents = {}
    for backbone, groups in parents.items():
        native_parents[backbone] = {}
        for vid, predictions in groups.items():
            source = {r['observed_frame_id']: r['detection'] for r in obs[vid]}
            values = [{k: row[k] for k in ('frame_id', 'x', 'y')} for row in predictions]
            assert len({p['frame_id'] for p in values}) == len(values)
            for event in values:
                d = source[event['frame_id']]
                assert d is not None and all(event[k] == d[k] for k in ('x', 'y'))
            native_parents[backbone][vid] = sorted(values, key=lambda p: p['frame_id'])
    assert sum(map(len, native_parents['P1_799'].values())) == 799
    assert sum(map(len, native_parents['frozen_release_855'].values())) == 855
    for vid in allowed:
        assert all(p in native_parents['frozen_release_855'][vid] for p in native_parents['P1_799'][vid])
    start = time.perf_counter()
    save(run / 'start_receipt.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
         'execution_seal_sha256': sha(seal_path), 'original_center_identity_verified': 1654,
         'memory_before_arms': memory(), 'raw_frames': 19778, 'videos': 121})
    summaries, all_decisions, raw_results = {}, {}, {}
    try:
        for backbone in policy['backbones']:
            for name in policy['filters']:
                arm = backbone + '__' + name
                outputs, diagnostics, seconds = [], {}, 0.
                for vid in sorted(allowed):
                    clip = native[vid]; original = native_parents[backbone][vid]
                    t0 = time.perf_counter()
                    if name == 'none':
                        final, detail = original, {'identity': True}
                    elif name == 'legacy_static_v001':
                        final, detail = old.apply_filter(original, obs[vid], width=clip['width'], height=clip['height'],
                                                        fps=float(Fraction(clip['native_average_rate'])))
                    else:
                        final, detail = new.apply_filter(original, obs[vid], width=clip['width'], height=clip['height'],
                                                        pts=clip['pts_seconds'])
                    seconds += time.perf_counter() - t0
                    assert len(final) <= len(original) and len({p['frame_id'] for p in final}) == len(final)
                    assert all(p in original for p in final)
                    diagnostics[vid] = detail
                    for event in final:
                        outputs.append({'clip_id': vid, 'native_frame_id': event['frame_id'],
                                        'pts_seconds': clip['pts_seconds'][event['frame_id']], 'x': event['x'], 'y': event['y']})
                save(run / arm / 'native_predictions.json', outputs)
                save(run / arm / 'decisions.json', diagnostics)
                raw_results[arm] = {}
                for mode, tolerance in [('strict', 0.), ('tolerance40ms', .040)]:
                    result = evaluator.evaluate(timeline, outputs, tolerance)
                    save(run / arm / (mode + '.json'), result)
                    raw_results[arm][mode] = result
                strict = raw_results[arm]['strict']
                baseline = raw_results[backbone + '__none']['strict']
                if name == 'none':
                    assert all(strict['metrics_on_evaluable_regions'][k] == v for k, v in policy['evaluation']['baseline_expected'][backbone].items())
                    reference = load(paths['P1_reference' if backbone == 'P1_799' else 'release_reference'])
                    assert strict == reference, 'Frozen baseline evaluation changed'
                retained = {(p['clip_id'], p['native_frame_id']) for p in outputs}
                removed = [p for p in baseline['event_outcomes'] if (p['clip_id'], p['native_frame_id']) not in retained]
                save(run / arm / 'removed_outputs.json', removed)
                summaries[arm] = {'output_count': len(outputs), 'filter_seconds': seconds,
                    'strict': strict['metrics_on_evaluable_regions'],
                    'unknown_excluded': strict['unknown_excluded_predictions'],
                    'tolerance40ms': raw_results[arm]['tolerance40ms']['metrics_on_evaluable_regions'],
                    'removed_assessments': dict(Counter(p['assessment'] for p in removed)),
                    'strict_per_camera_family': strict['per_camera_family']}
                all_decisions[arm] = diagnostics
        key = 'P1_799__static_native_pts_confirmed_visits_v001'
        original, candidate = summaries['P1_799__none']['strict'], summaries[key]['strict']
        advance = candidate['tp'] == original['tp'] and candidate['fp'] < original['fp']
        differences = {}
        for backbone in policy['backbones']:
            old_kept = {(r['clip_id'], r['native_frame_id']) for r in raw_results[backbone + '__legacy_static_v001']['strict']['event_outcomes']}
            new_kept = {(r['clip_id'], r['native_frame_id']) for r in raw_results[backbone + '__static_native_pts_confirmed_visits_v001']['strict']['event_outcomes']}
            base = {(r['clip_id'], r['native_frame_id']): r for r in raw_results[backbone + '__none']['strict']['event_outcomes']}
            differences[backbone] = [{'clip_id': vid, 'native_frame_id': frame,
                'legacy_kept': (vid, frame) in old_kept, 'new_kept': (vid, frame) in new_kept,
                'original_assessment': base[(vid, frame)]['assessment']}
                for vid, frame in sorted(old_kept ^ new_kept)]
        save(run / 'legacy_new_differences.json', differences)
        report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'runtime_trial_eligible' if advance else 'do_not_deploy_static_candidate',
            'advance_to_runtime_trial': advance, 'runtime_adopted': False, 'arms': summaries,
            'legacy_new_differences': differences,
            'wall_seconds': time.perf_counter() - start, 'memory_after_arms': memory(),
            'execution_seal_sha256': sha(seal_path), 'candidate_sha256': sha(paths['new_filter']),
            'new_implementation_count': 1, 'cache_arm_count': 6, 'evaluation_calls': 12,
            'model_calls': 0, 'training': 0, 'ssh': 0, 'protected_payloads_used': False,
            'limits': policy['limits'], 'source': 'provisional_development_temporal_metrics',
            'artifacts_sha256': {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*')) if p.is_file()}}
        save(run / 'report.json', report)
        save(run / 'run_status.json', {'completed': True, 'exit_code': 0, 'report_sha256': sha(run / 'report.json')})
        save(HERE / 'analysis/static_result_v001.json', {k: v for k, v in report.items() if k != 'artifacts_sha256'})
        print(json.dumps({'status': report['status'], 'arms': {k: {'strict': v['strict'], 'removed': v['removed_assessments']} for k, v in summaries.items()}}))
    except Exception:
        save(run / 'run_status.json', {'completed': False, 'exit_code': 1, 'error': traceback.format_exc()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true'); action.add_argument('--execute', action='store_true')
    parser.add_argument('--checks', type=Path)
    args = parser.parse_args()
    if args.prepare:
        parser.error('--checks required') if args.checks is None else prepare(args.checks.resolve())
    else:
        evaluate()
