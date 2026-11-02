"""Frozen, deterministic leave-family-out development comparison on local CPU."""
from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys
import time
import traceback

import numpy as np

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
REUSE = ROOT / 'experiments/20261103_annotation_reuse'
FOUND = ROOT / 'experiments/20261102_research_foundation'
RELEASE = ROOT / 'experiments/20261102_close_contact_release'
RUNTIME = HERE / 'versions/type_v001/participant/pingpang/participant/candidate_type_v001'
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
    value = importlib.util.module_from_spec(spec); sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def prepare(feature_checks, linear_checks):
    reuse = load(REUSE / 'analysis/protocol_v001.json')
    old = load(REUSE / 'runs/reuse_evaluation_v001/report.json')
    local = {'dataset': HERE / 'runs/dataset_v001/dataset.npz',
             'dataset_receipt': HERE / 'runs/dataset_v001/receipt.json',
             'dataset_summary': HERE / 'runs/dataset_v001/summary.json',
             'candidate_records': HERE / 'runs/dataset_v001/candidate_records.jsonl',
             'dataset_protocol': HERE / 'data/dataset_protocol_v001.json',
             'method': HERE / 'analysis/type_protocol_v001.json', 'runner': Path(__file__),
             'features': RUNTIME / 'features.py', 'linear': RUNTIME / 'linear.py',
             'feature_checks': feature_checks, 'linear_checks': linear_checks,
             'timeline': REUSE / 'runs/reuse_prepare_v001/timeline.json',
             'P1_reference': REUSE / 'runs/reuse_evaluation_v001/P1/strict.json',
             'release_reference': REUSE / 'runs/reuse_evaluation_v001/conditional_release/strict.json',
             'P1_predictions': FOUND / 'cache/server_native121_evidence_v001/S1/predictions.jsonl',
             'release_predictions': RELEASE / 'runs/release_v001/predictions.jsonl'}
    sources = {key: reuse['source_inputs'][key] for key in ('development', 'protected_ids', 'native_index', 'evaluator')}
    sources.update({key: {'path': path.relative_to(ROOT).as_posix(), 'sha256': sha(path)} for key, path in local.items()})
    assert sources['timeline']['sha256'] == old['timeline_sha256']
    assert sources['P1_predictions']['sha256'] == old['input_hashes']['P1']
    assert sources['release_predictions']['sha256'] == old['input_hashes']['conditional_release']
    assert sources['P1_reference']['sha256'] == old['output_sha256']['P1/strict.json']
    assert sources['release_reference']['sha256'] == old['output_sha256']['conditional_release/strict.json']
    for key, expected in sources.items():
        assert sha(ROOT / expected['path']) == expected['sha256'], key
    feature_receipt, linear_receipt = load(feature_checks), load(linear_checks)
    assert feature_receipt['passed'] is True and linear_receipt['passed'] is True
    assert feature_receipt['features_sha256'] == sources['features']['sha256']
    assert linear_receipt['linear_sha256'] == sources['linear']['sha256']
    assert linear_receipt['protocol_sha256'] == sources['method']['sha256']
    dataset_receipt = load(local['dataset_receipt'])
    assert dataset_receipt['status'] == 'frozen_before_training' and dataset_receipt['no_training_executed'] is True
    assert dataset_receipt['features_sha256'] == sources['features']['sha256']
    assert dataset_receipt['method_protocol_sha256'] == sources['method']['sha256']
    assert dataset_receipt['dataset_protocol_sha256'] == sources['dataset_protocol']['sha256']
    for name, expected in dataset_receipt['output_sha256'].items():
        path = (HERE / 'runs/dataset_v001' / name).resolve()
        assert path.is_relative_to((HERE / 'runs/dataset_v001').resolve()) and sha(path) == expected
    for spec in dataset_receipt['verified_inputs']:
        path = (ROOT / spec['path']).resolve()
        assert path.is_relative_to(ROOT) and sha(path) == spec['sha256']
    save(HERE / 'analysis/execution_v001.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
         'sources': sources, 'numpy_version': np.__version__, 'python_version': sys.version,
         'real_model_fits_before_seal': 0, 'candidate_count': 1, 'protected_payloads_used': False})
    print(json.dumps({'status': 'ready_for_fixed_local_CPU_training', 'sources': len(sources)}))


def read_predictions(path, allowed, clips):
    outputs = []
    with path.open('rb') as stream:
        for raw in stream:
            if not raw.strip():
                continue
            ids = ID.findall(raw)
            assert len(ids) == 1 and ids[0].decode('ascii') in allowed, 'ID rejected before payload parse'
            vid = ids[0].decode('ascii'); row = json.loads(raw); frame = row['frame_id']
            assert row['video_id'] == vid and type(frame) is int and 0 <= frame < clips[vid]['frame_count']
            assert all(np.isfinite(row[k]) for k in ('x', 'y'))
            outputs.append({'clip_id': vid, 'native_frame_id': frame, 'pts_seconds': clips[vid]['pts_seconds'][frame],
                            'x': row['x'], 'y': row['y']})
    assert len({(p['clip_id'], p['native_frame_id']) for p in outputs}) == len(outputs)
    return outputs


def keep_event(index, scores, context):
    if not context[index]:
        return True, 'insufficient_context'
    row = scores[index]
    assert np.isfinite(row).all()
    margin = float(max(row[1], row[2]) - row[0])
    return margin <= 1e-9, 'table_or_numerical_tie' if margin <= 1e-9 else 'other_type_wins'


def filter_outputs(parent, ids, scores, context):
    kept, removed = [], []
    for event in parent:
        index = ids[(event['clip_id'], event['native_frame_id'])]
        keep, reason = keep_event(index, scores, context)
        if keep:
            kept.append(dict(event))
        else:
            removed.append({'event': dict(event), 'candidate_index': index, 'scores': scores[index].tolist(), 'reason': reason})
    assert all(p in parent for p in kept) and len(kept) + len(removed) == len(parent)
    return kept, removed


def compact(result):
    return {'metrics': result['metrics_on_evaluable_regions'], 'output_count': result['total_predictions'],
            'unknown_excluded': result['unknown_excluded_predictions'], 'families': result['per_camera_family']}


def evaluate():
    run = HERE / 'runs/lofo_v001'
    if run.exists():
        raise FileExistsError('Never overwrite a trained experiment')
    started = time.perf_counter(); seal_path = HERE / 'analysis/execution_v001.json'; seal = load(seal_path)
    paths = {key: ROOT / item['path'] for key, item in seal['sources'].items()}
    for key, path in paths.items():
        assert sha(path) == seal['sources'][key]['sha256'], key
    assert np.__version__ == seal['numpy_version']
    policy = load(paths['method'])
    allowed, protected = set(load(paths['development'])['video_ids']), set(load(paths['protected_ids'])['video_ids'])
    assert len(allowed) == 121 and len(protected) == 33 and not allowed & protected
    with np.load(paths['dataset'], allow_pickle=False) as archive:
        video_ids = archive['video_id'].astype(str)
        assert len(video_ids) == 921 and set(video_ids) <= allowed and not set(video_ids) & protected
        fields = {key: archive[key].copy() for key in archive.files}
    X, y = fields['X'], fields['y']; eligible, context = fields['eligible'], fields['context_sufficient']
    families, frames = fields['camera_family'].astype(str), fields['native_frame']
    assert X.shape == (921, 45) and X.dtype == np.float64 and np.isfinite(X).all()
    assert eligible.dtype == context.dtype == np.bool_ and np.all(~eligible | context)
    assert np.all(~eligible | ((y >= 0) & (y <= 2)))
    ids = {(str(vid), int(frame)): i for i, (vid, frame) in enumerate(zip(video_ids, frames))}
    assert len(ids) == 921
    evaluator = module(paths['evaluator'], 'type_frozen_evaluator')
    timeline = load(paths['timeline']); clips = evaluator.validate_timeline(timeline); assert set(clips) == allowed
    native = {clip['clip_id']: clip for clip in load(paths['native_index'])['clips']}
    for i, (vid, frame) in enumerate(zip(video_ids, frames)):
        assert families[i] == native[vid]['camera_family']
        assert fields['native_pts'][i] == native[vid]['pts_seconds'][int(frame)] == clips[vid]['pts_seconds'][int(frame)]
    parent = {'P1': read_predictions(paths['P1_predictions'], allowed, clips),
              'release_diagnostic': read_predictions(paths['release_predictions'], allowed, clips)}
    assert len(parent['P1']) == 799 and len(parent['release_diagnostic']) == 855
    assert all(event in parent['release_diagnostic'] for event in parent['P1'])
    for key, member_field in [('P1', 'p1_member'), ('release_diagnostic', 'release_member')]:
        members = {(p['clip_id'], p['native_frame_id']) for p in parent[key]}
        assert members == {candidate for candidate, index in ids.items() if fields[member_field][index]}
    baselines = {key: evaluator.evaluate(timeline, values, 0.) for key, values in parent.items()}
    assert baselines['P1'] == load(paths['P1_reference'])
    assert baselines['release_diagnostic'] == load(paths['release_reference'])
    linear = module(paths['linear'], 'type_linear_fixed')
    group_names = sorted(set(families)); assert len(group_names) == 10
    save(run / 'start_receipt.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
         'execution_seal_sha256': sha(seal_path), 'family_count': 10, 'source_rows': 921,
         'eligible_training_samples': int(eligible.sum()), 'model_config': policy['model']})
    scores = np.zeros((921, 3), dtype=np.float64); assigned = np.zeros(921, dtype=bool); fold_receipts = []
    try:
        for family in group_names:
            train = eligible & (families != family)
            test = families == family; predict = test & context
            assert not np.any(train & test) and set(np.unique(y[train])) == {0, 1, 2}
            t0 = time.perf_counter(); model, diag = linear.fit(X[train], y[train], policy['model']); fit_seconds = time.perf_counter() - t0
            assert np.isfinite(X[train]).all()
            scores[predict] = linear.predict_scores(model, X[predict])
            assigned[test] = True
            model_path = run / 'weights' / (family + '.json'); save(model_path, model)
            receipt = {'held_out_family': family, 'training_count': int(train.sum()),
                'training_classes': {str(k): int((y[train] == k).sum()) for k in range(3)},
                'held_out_labeled': int((eligible & test).sum()), 'held_out_candidates': int(test.sum()),
                'context_scored': int(predict.sum()), 'training_indices': np.where(train)[0].tolist(),
                'held_out_indices': np.where(test)[0].tolist(), 'fit_seconds': fit_seconds,
                'model_sha256': sha(model_path), 'diagnostics': diag}
            save(run / 'folds' / (family + '.json'), receipt); fold_receipts.append(receipt)
        assert assigned.all() and np.isfinite(scores).all()
        np.save(run / 'oof_scores.npy', scores, allow_pickle=False)
        confusion = np.zeros((3, 3), dtype=int)
        for expected, predicted in zip(y[eligible], scores[eligible].argmax(axis=1)):
            confusion[expected, predicted] += 1
        summaries, results = {}, {}
        for backbone, original in parent.items():
            kept, removed = filter_outputs(original, ids, scores, context)
            save(run / backbone / 'oof_predictions.json', kept)
            save(run / backbone / 'oof_removed.json', removed)
            original_classes = {(p['clip_id'], p['native_frame_id']): p['assessment'] for p in baselines[backbone]['event_outcomes']}
            removed_counts = Counter(original_classes[(r['event']['clip_id'], r['event']['native_frame_id'])] for r in removed)
            results[backbone] = {}
            for mode, tolerance in [('strict', 0.), ('tolerance40ms', .040)]:
                result = evaluator.evaluate(timeline, kept, tolerance); results[backbone][mode] = result
                save(run / backbone / (mode + '.json'), result)
            summaries[backbone] = {'parent': compact(baselines[backbone]), 'oof': compact(results[backbone]['strict']),
                                  'diagnostic40ms': compact(results[backbone]['tolerance40ms']),
                                  'removed_assessments': dict(removed_counts)}
        base = baselines['P1']; candidate = results['P1']['strict']
        a = {r['camera_family']: r for r in base['per_camera_family']}
        b = {r['camera_family']: r for r in candidate['per_camera_family']}
        assert set(a) == set(b) == set(group_names)
        base_macro = sum(r['f1'] for r in a.values()) / len(a)
        candidate_macro = sum(r['f1'] for r in b.values()) / len(b)
        gains = [family for family in a if b[family]['f1'] > a[family]['f1']]
        gate = {'micro_f1_increased': candidate['metrics_on_evaluable_regions']['f1'] > base['metrics_on_evaluable_regions']['f1'],
                'family_macro_f1_not_lower': candidate_macro >= base_macro,
                'at_least_two_gaining_families': len(gains) >= 2,
                'parent_family_macro_f1': base_macro, 'candidate_family_macro_f1': candidate_macro,
                'gaining_families': gains}
        advance = all(gate[k] for k in ('micro_f1_increased', 'family_macro_f1_not_lower', 'at_least_two_gaining_families'))
        final_info = None
        if advance:
            t0 = time.perf_counter(); final_model, diagnostics = linear.fit(X[eligible], y[eligible], policy['model'])
            final_fit_seconds = time.perf_counter() - t0
            final_path = RUNTIME / 'weights/type_model.json'; save(final_path, final_model)
            final_scores = np.zeros((921, 3), dtype=np.float64)
            final_scores[context] = linear.predict_scores(final_model, X[context])
            kept, removed = filter_outputs(parent['P1'], ids, final_scores, context)
            save(run / 'final_fit/predictions.json', kept); save(run / 'final_fit/removed.json', removed)
            final_result = evaluator.evaluate(timeline, kept, 0.); save(run / 'final_fit/strict.json', final_result)
            final_info = {'weight_path': final_path.relative_to(HERE).as_posix(), 'weight_sha256': sha(final_path),
                'fit_seconds': final_fit_seconds, 'training_count': int(eligible.sum()),
                'diagnostics': diagnostics, 'cached_final': compact(final_result),
                'claim': 'Final fit uses all eligible development samples. Its score is not the leave-family-out result.'}
        report = {'created_utc': datetime.now(timezone.utc).isoformat(), 'method_sha256': sha(paths['method']),
            'execution_seal_sha256': sha(seal_path), 'status': 'prepare_real_runtime_trial' if advance else 'do_not_advance_this_type_model',
            'advance_to_runtime_trial': advance, 'adopted': False, 'gate': gate, 'comparison': summaries,
            'labeled_oof_confusion': confusion.tolist(), 'training_samples': int(eligible.sum()),
            'training_class_counts': {str(k): int((y[eligible] == k).sum()) for k in range(3)},
            'model_fits': 10 + int(advance), 'steps_per_fit': 400, 'folds': fold_receipts,
            'final_model': final_info, 'wall_seconds': time.perf_counter() - started,
            'numpy_version': np.__version__, 'new_ball_model_inference': 0, 'gpu': 0, 'ssh': 0,
            'claim': 'Grouped development temporal comparison. No independent hidden-test score or protected33 evaluation.',
            'artifacts_sha256': {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob('*')) if p.is_file()}}
        save(run / 'report.json', report)
        save(HERE / 'analysis/type_result_v001.json', {k: v for k, v in report.items() if k not in ('artifacts_sha256', 'folds')})
        save(run / 'run_status.json', {'completed': True, 'exit_code': 0, 'report_sha256': sha(run / 'report.json')})
        print(json.dumps({'status': report['status'], 'P1': summaries['P1'], 'fits': report['model_fits'], 'gate': gate}))
    except Exception:
        save(run / 'failure.json', {'completed': False, 'exit_code': 1, 'error': traceback.format_exc()})
        raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument('--prepare', action='store_true'); action.add_argument('--execute', action='store_true')
    parser.add_argument('--feature-checks', type=Path); parser.add_argument('--linear-checks', type=Path)
    args = parser.parse_args()
    if args.prepare:
        if args.feature_checks is None or args.linear_checks is None:
            parser.error('Both synthetic check receipts are required')
        prepare(args.feature_checks.resolve(), args.linear_checks.resolve())
    else:
        evaluate()
