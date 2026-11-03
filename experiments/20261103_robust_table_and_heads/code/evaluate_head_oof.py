"""Evaluate three frozen deletion-only OOF arms using the sealed timeline scorer."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re
import sys
import time
import traceback
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
REUSE = ROOT / 'experiments/20261103_annotation_reuse'
RESERVOIR = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001'
ID = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')
READ_INPUTS = {}

def input_hash(path):
    path = path.resolve()
    digest = sha(path)
    require(path not in READ_INPUTS or READ_INPUTS[path] == digest, 'Input changed while reading: ' + str(path))
    READ_INPUTS[path] = digest
    return digest

def load(path):
    input_hash(path)
    value = json.loads(path.read_text(encoding='utf-8-sig'))
    input_hash(path)
    return value

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8', newline='\n') as out:
        json.dump(obj, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write('\n')

def require(condition, message):
    if not condition:
        raise ValueError(message)

def probability(row, key, count):
    p = row[key]
    require(isinstance(p, list) and len(p) == count, 'Probability dimension differs')
    require(all(type(x) in (int, float) and math.isfinite(x) and 0 <= x <= 1 for x in p), 'Invalid probability')
    require(abs(sum(p) - 1) <= 1e-5, 'Probabilities are not normalized')
    return p

def decisions(row):
    t, m = probability(row, 'tcn_probabilities', 2), probability(row, 'mlp_probabilities', 3)
    a, b = t[1] > t[0], m[1] > m[0] and m[1] > m[2]
    expected = {'tcn_delete': a, 'mlp_delete': b, 'joint_delete': a and b}
    require(all(type(row[k]) is bool and row[k] == v for k, v in expected.items()), 'Deletion rule differs')
    return expected

def allowed_rows(path, allowed):
    input_hash(path)
    rows = []
    for raw in path.read_bytes().splitlines():
        if not raw.strip():
            continue
        found = ID.findall(raw)
        require(len(found) == 1 and found[0].decode('ascii') in allowed, 'Source ID rejected before JSON parse')
        row = json.loads(raw)
        require(row['video_id'] == found[0].decode('ascii'), 'ID mismatch')
        rows.append(row)
    input_hash(path)
    return rows

def verify_oof_lineage(run, report, rows, allowed):
    dataset = Path(report['dataset_path']).resolve()
    require(dataset.is_relative_to(EXP.resolve()), 'Dataset outside this isolated experiment')
    manifest_path = dataset / 'manifest.json'
    require(input_hash(manifest_path) == report['dataset_manifest_sha256'], 'Training dataset manifest differs')
    manifest = load(manifest_path)
    records = {r['path']: r for r in manifest['files']}
    for rel in ('metadata/index.jsonl', 'splits/folds.json'):
        require(input_hash(dataset / rel) == records[rel]['sha256'], 'Dataset index/folds differ')
    index = allowed_rows(dataset / 'metadata/index.jsonl', allowed)
    folds = load(dataset / 'splits/folds.json')['folds']
    require(len(index) == len(rows) == 921 and len(folds) == 10, 'Dataset/OOF lineage size differs')
    for i, (m, p) in enumerate(zip(index, rows)):
        require(m['row_index'] == i and all(m[k] == p[k] for k in ('candidate_id', 'video_id', 'native_frame'))
                and m['camera_family'] == p['held_out_family'], 'OOF lineage shifted')
    receipts = report['fit_receipts']
    require(len(receipts) == 20, 'Missing fit receipts')
    checked = set()
    for receipt in receipts:
        fold_id, kind = receipt['fold_id'], receipt['kind']
        require(type(fold_id) is int and 0 <= fold_id < 10 and kind in ('tcn', 'mlp')
                and (fold_id, kind) not in checked, 'Invalid/duplicate fit identity')
        checked.add((fold_id, kind))
        fold = folds[fold_id]
        require(fold['fold_id'] == fold_id and receipt['held_out_family'] == fold['held_out_family']
                and receipt['status'] == 'completed' and receipt['exit_code'] == 0, 'Fit receipt incomplete or wrong group')
        folder = run / 'folds' / f'{fold_id:02d}_{kind}'
        status_path = folder / 'fit_status.json'
        require(input_hash(status_path) == receipt['fit_status_sha256'], 'Fit status differs')
        status = load(status_path)
        require(status['completed'] is True and status['exit_code'] == 0 and status['epochs'] == 80, 'Fit did not complete fixed epochs')
        job = load(folder / 'job.json')
        require(job['dataset_manifest_sha256'] == report['dataset_manifest_sha256']
                and job['protocol_sha256'] == report['protocol_sha256']
                and job['fold_id'] == fold_id and job['kind'] == kind, 'Fit job/source identity differs')
        require(input_hash(folder / 'row_indices.npz') == status['output_sha256']['row_indices.npz']
                and input_hash(folder / 'heldout_scores.npz') == status['output_sha256']['heldout_scores.npz'], 'Fit prediction/index artifact differs')
        with np.load(folder / 'row_indices.npz', allow_pickle=False) as z:
            require(z['train_rows'].tolist() == fold['train_rows'][kind] and z['held_out_rows'].tolist() == fold['held_out_rows'], 'Actual train/heldout rows differ')
            require(not set(z['train_rows'].tolist()) & set(z['held_out_rows'].tolist()), 'Training/heldout overlap')
        with np.load(folder / 'heldout_scores.npz', allow_pickle=False) as z:
            positions, probabilities = z['row_indices'].tolist(), z['probabilities']
            require(positions == fold['held_out_rows'], 'Predictions are from wrong fold')
            expected = np.asarray([rows[i][kind + '_probabilities'] for i in positions])
            require(np.array_equal(probabilities, expected), 'OOF scores differ from actual heldout model outputs')
    require(checked == {(i, k) for i in range(10) for k in ('tcn', 'mlp')}, 'Missing OOF fold/model')

def compact(result):
    groups = result['per_camera_family']
    return {'metrics': result['metrics_on_evaluable_regions'], 'output_count': result['total_predictions'],
            'unknown_excluded': result['unknown_excluded_predictions'], 'families': groups,
            'family_macro_f1': sum(x['f1'] for x in groups) / len(groups)}

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--training-run', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    require(not args.output.exists(), 'Never overwrite evaluation results')
    args.output.mkdir(parents=True)
    start = time.perf_counter()
    receipt = {'started_utc': datetime.now(timezone.utc).isoformat(), 'argv': sys.argv,
               'code_sha256': sha(Path(__file__)), 'completed': False, 'exit_code': 1}
    try:
        policy = load(EXP / 'data/event_evaluation_protocol_v001.json')
        training_policy_path = EXP / 'data/head_training_protocol_v001.json'
        input_hash(training_policy_path)
        train_status = load(args.training_run / 'run_status.json')
        train_report_path = args.training_run / 'report.json'
        train_report = load(train_report_path)
        require(train_status['completed'] is True and train_status['exit_code'] == 0, 'Training batch not completed')
        require(train_status['report_sha256'] == sha(train_report_path), 'Training report differs')
        require(train_report['model_fits'] == 20 and train_report['epochs_per_fit'] == 80
                and train_report['final_full121_fit'] is False, 'Training scope differs')
        require(train_report['protocol_sha256'] == sha(training_policy_path), 'Training protocol differs')
        oof_path = args.training_run / 'oof_predictions.jsonl'
        require(sha(oof_path) == train_report['oof_predictions_sha256'], 'OOF hash differs')
        reuse_policy = load(REUSE / 'analysis/protocol_v001.json')
        sources = {key: reuse_policy['source_inputs'][key]
                   for key in ('development', 'protected_ids', 'native_index', 'evaluator')}
        for key, source in sources.items():
            require(sha(ROOT / source['path']) == source['sha256'], 'Frozen source differs: ' + key)
        allowed = set(load(ROOT / sources['development']['path'])['video_ids'])
        protected = set(load(ROOT / sources['protected_ids']['path'])['video_ids'])
        require(len(allowed) == 121 and len(protected) == 33 and not allowed & protected, 'Data roles differ')
        old_report = load(REUSE / 'runs/reuse_evaluation_v001/report.json')
        timeline_path = REUSE / 'runs/reuse_prepare_v001/timeline.json'
        parent_path = ROOT / 'experiments/20261102_research_foundation/cache/server_native121_evidence_v001/S1/predictions.jsonl'
        baseline_path = REUSE / 'runs/reuse_evaluation_v001/P1/strict.json'
        evaluator_path = ROOT / sources['evaluator']['path']
        require(sha(timeline_path) == policy['timeline_sha256'] == old_report['timeline_sha256'], 'Timeline differs')
        require(sha(parent_path) == policy['parent_predictions_sha256'] == old_report['input_hashes']['P1'], 'Parent differs')
        require(sha(evaluator_path) == policy['evaluator_sha256'], 'Scorer differs')
        require(sha(baseline_path) == old_report['output_sha256']['P1/strict.json'], 'Historical baseline score differs')
        spec = importlib.util.spec_from_file_location('heads_frozen_timeline_evaluator', evaluator_path)
        evaluator = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = evaluator
        spec.loader.exec_module(evaluator)
        timeline = load(timeline_path)
        clips = evaluator.validate_timeline(timeline)
        require(set(clips) == allowed, 'Timeline contains unauthorized/missing source')
        native = {x['clip_id']: x for x in load(ROOT / sources['native_index']['path'])['clips']}
        oof = allowed_rows(oof_path, allowed)
        require(len(oof) == 921, 'OOF count differs')
        verify_oof_lineage(args.training_run, train_report, oof, allowed)
        by_id = {}
        for row in oof:
            vid, frame = row['video_id'], row['native_frame']
            require(type(frame) is int and 0 <= frame < clips[vid]['frame_count'], 'Invalid native center')
            key = (vid, frame)
            require(key not in by_id and row['candidate_id'] == f'{vid}:{frame}', 'Duplicate/shifted OOF center')
            require(row['held_out_family'] == native[vid]['camera_family'], 'OOF source/fold mismatch')
            decisions(row)
            by_id[key] = row
        # Candidate identity is separately sealed, never inferred from final predictions.
        require(sha(RESERVOIR / 'manifest.json') == '18c7105452349dda0cf2400f75b98e8bc625b73055fbdb9874a31c4be15494a2',
                'Candidate manifest identity differs')
        manifest = load(RESERVOIR / 'manifest.json')
        candidate_path = RESERVOIR / 'runtime/candidates.jsonl'
        expected = next(x for x in manifest['files'] if x['path'] == 'runtime/candidates.jsonl')
        require(sha(candidate_path) == expected['sha256'], 'Original candidate reservoir differs')
        candidates = allowed_rows(candidate_path, allowed)
        require({(r['video_id'], r['native_frame']) for r in candidates} == set(by_id), 'OOF omitted/added a candidate')
        centers = {(r['video_id'], r['native_frame']): r['center_observation'] for r in candidates}
        parent = []
        for p in allowed_rows(parent_path, allowed):
            key = (p['video_id'], p['frame_id'])
            require(key in by_id and p['x'] == centers[key]['x'] and p['y'] == centers[key]['y'], 'Parent center XY differs')
            parent.append({'clip_id': p['video_id'], 'native_frame_id': p['frame_id'],
                           'pts_seconds': clips[p['video_id']]['pts_seconds'][p['frame_id']], 'x': p['x'], 'y': p['y']})
        require(len(parent) == 799 and len({(p['clip_id'], p['native_frame_id']) for p in parent}) == 799, 'Parent membership differs')
        results, summary = {}, {}
        baseline_reference = load(baseline_path)
        input_hash(Path(__file__))
        input_hash(evaluator_path)
        source_seal = {'protocol_sha256': sha(EXP / 'data/event_evaluation_protocol_v001.json'),
                       'training_protocol_sha256': sha(training_policy_path), 'training_report_sha256': sha(train_report_path),
                       'oof_sha256': sha(oof_path), 'timeline_sha256': sha(timeline_path),
                       'parent_sha256': sha(parent_path), 'evaluator_sha256': sha(evaluator_path),
                       'all_read_inputs': {str(p.relative_to(ROOT.resolve())): digest for p, digest in READ_INPUTS.items()}}
        save(args.output / 'source_seal.json', source_seal)
        require(all(sha(p) == digest for p, digest in READ_INPUTS.items()), 'Input changed before scoring')
        base = evaluator.evaluate(timeline, parent, 0.)
        require(base == baseline_reference, 'Parent strict score not reproduced exactly')
        original_assessments = {(p['clip_id'], p['native_frame_id']): p['assessment'] for p in base['event_outcomes']}
        for arm in ('parent', 'tcn', 'mlp', 'joint'):
            kept, removed = [], []
            for event in parent:
                row = by_id[(event['clip_id'], event['native_frame_id'])]
                delete = arm != 'parent' and row[arm + '_delete']
                (removed if delete else kept).append(event)
            require(len(kept) + len(removed) == 799, 'Deletion accounting differs')
            save(args.output / arm / 'predictions.json', kept)
            save(args.output / arm / 'removed.json', removed)
            results[arm] = {}
            for name, tolerance in [('strict', 0.), ('tolerance40ms', .040)]:
                score = evaluator.evaluate(timeline, kept, tolerance)
                save(args.output / arm / (name + '.json'), score)
                results[arm][name] = score
            summary[arm] = {mode: compact(score) for mode, score in results[arm].items()}
            summary[arm]['removed_parent_assessments'] = dict(Counter(
                original_assessments[(p['clip_id'], p['native_frame_id'])] for p in removed))
        parent_summary = summary['parent']['strict']
        parent_groups = {x['camera_family']: x for x in parent_summary['families']}
        gates = {}
        for arm in ('tcn', 'mlp', 'joint'):
            arm_summary = summary[arm]['strict']
            groups = {x['camera_family']: x for x in arm_summary['families']}
            require(set(groups) == set(parent_groups) and len(groups) == 10, 'Source group coverage differs')
            gains = [g for g in groups if groups[g]['f1'] > parent_groups[g]['f1']]
            gate = {'micro_f1_increased': arm_summary['metrics']['f1'] > parent_summary['metrics']['f1'],
                    'macro_f1_not_lower': arm_summary['family_macro_f1'] >= parent_summary['family_macro_f1'],
                    'at_least_two_gaining_families': len(gains) >= 2, 'gaining_families': gains}
            gate['advance_to_additional_validation'] = all(gate[k] for k in
                ('micro_f1_increased', 'macro_f1_not_lower', 'at_least_two_gaining_families'))
            gates[arm] = gate
        require(all(sha(p) == digest for p, digest in READ_INPUTS.items()), 'Input changed during scoring')
        report = {'schema': 'candidate_heads_oof_event_comparison.v1', 'completed': True,
                  'source_seal': source_seal, 'comparison': summary, 'research_screening': gates,
                  'model_fits_this_scorer': 0, 'evaluation_calls': 9, 'baseline_exactly_reproduced': True,
                  'adopted': False, 'public15_scored': False, 'protected33_payloads': False,
                  'new_ball_or_3D_inference': 0, 'claim': policy['interpretation'],
                  'wall_seconds': time.perf_counter() - start}
        save(args.output / 'report.json', report)
        receipt.update(completed=True, exit_code=0, report_sha256=sha(args.output / 'report.json'))
        print(json.dumps({'completed': True, 'strict': {k: v['strict']['metrics'] for k, v in summary.items()}, 'gates': gates}))
    except Exception:
        receipt['error'] = traceback.format_exc()
        print(receipt['error'], file=sys.stderr)
    finally:
        receipt['finished_utc'] = datetime.now(timezone.utc).isoformat()
        receipt['wall_seconds'] = time.perf_counter() - start
        save(args.output / 'run_status.json', receipt)
    return receipt['exit_code']

if __name__ == '__main__':
    raise SystemExit(main())
