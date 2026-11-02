"""Compare frozen cached outputs only after original-label reuse is sealed.

The entry point requires --execute. Preparing/importing this module does not
open predictions. Strict evaluation is primary; 40 ms is diagnostic only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

import reuse_prepare as prepare

ID = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')
PREDICTION_PATHS = {
    'P1': prepare.FOUND / 'cache/server_native121_evidence_v001/S1/predictions.jsonl',
    'conditional_release': prepare.ROOT / 'experiments/20261102_close_contact_release/runs/release_v001/predictions.jsonl',
}
EXPECTED_ROWS = {'P1': 799, 'conditional_release': 855}
EXPECTED_PREDICTION_HASHES = {
    'P1': 'f86e186a655086a0fa43776b0b27fe2b11e13d44b2068c28f6b5fc069048cf56',
    'conditional_release': '8ca58b565f8e011842766e1d2653335afd382a1156cdb1571e24480ece4a652a',
}


def key(row):
    return row['clip_id'], row['native_frame_id']


def read_predictions(path, expected_hash, allowed, protected, clips):
    prepare.require(not allowed & protected and set(clips) <= allowed, 'Prediction authorization scope is invalid')
    prepare.require(prepare.sha(path) == expected_hash, 'Frozen prediction file changed')
    rows = []
    with Path(path).open('rb') as stream:
        for number, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            ids = ID.findall(raw)
            prepare.require(len(ids) == 1, 'Ambiguous raw prediction video ID')
            vid = ids[0].decode('ascii')
            prepare.require(vid in allowed and vid not in protected and vid in clips,
                            'Prediction ID rejected before JSON payload parsing')
            row = json.loads(raw)
            prepare.require(row['video_id'] == vid, 'Decoded prediction ID differs from authorized ID')
            frame = row['frame_id']
            prepare.require(prepare.integer(frame) and 0 <= frame < clips[vid]['frame_count'],
                            'Prediction frame outside native display-order axis')
            prepare.require(prepare.finite(row['x']) and prepare.finite(row['y']), 'Non-finite source prediction coordinate')
            rows.append({'clip_id': vid, 'native_frame_id': frame,
                         'pts_seconds': clips[vid]['pts_seconds'][frame], 'x': row['x'], 'y': row['y']})
    return rows


def validate_parent_candidate(parent_rows, candidate_rows, expected_rows=None):
    parent, candidate = {key(row): row for row in parent_rows}, {key(row): row for row in candidate_rows}
    prepare.require(len(parent) == len(parent_rows) and len(candidate) == len(candidate_rows),
                    'Duplicate native-frame prediction; refusing to collapse or score it')
    if expected_rows is not None:
        prepare.require(len(parent_rows) == expected_rows['P1'] and len(candidate_rows) == expected_rows['conditional_release'],
                        'Frozen output row counts changed')
    prepare.require(all(candidate.get(k) == row for k, row in parent.items()),
                    'Candidate does not preserve every frozen parent frame and coordinate')
    return parent, candidate, set(candidate) - set(parent)


def redundancy_ids(result):
    eligible = {pid for values in result['matching']['adjacency'].values() for pid in values}
    return {row['prediction_id'] for row in result['event_outcomes']
            if row['assessment'] == 'fp_in_evaluable_range' and row['prediction_id'] in eligible}


def compare_results(parent_result, candidate_result, parent, added, clips):
    left = {key(row): row for row in parent_result['event_outcomes']}
    right = {key(row): row for row in candidate_result['event_outcomes']}
    added_rows = [{**right[k], 'camera_family': clips[k[0]]['camera_family']} for k in sorted(added)]
    parent_redundant, candidate_redundant = redundancy_ids(parent_result), redundancy_ids(candidate_result)
    for row in added_rows:
        row['same_event_redundant_fp'] = row['prediction_id'] in candidate_redundant
    old_changes = [{'clip_id': k[0], 'native_frame_id': k[1], 'parent': left[k]['assessment'],
                    'candidate': right[k]['assessment']}
                   for k in sorted(parent) if left[k]['assessment'] != right[k]['assessment']]
    old_tp_to_fp = [row for row in old_changes if row['parent'] == 'tp' and row['candidate'] == 'fp_in_evaluable_range']
    a, b = parent_result['metrics_on_evaluable_regions'], candidate_result['metrics_on_evaluable_regions']
    families = sorted({clip['camera_family'] for clip in clips.values()})
    parent_family = {row['camera_family']: row for row in parent_result['per_camera_family']}
    candidate_family = {row['camera_family']: row for row in candidate_result['per_camera_family']}
    by_family = []
    for family in families:
        additions = [row for row in added_rows if row['camera_family'] == family]
        aa, bb = parent_family[family], candidate_family[family]
        by_family.append({'camera_family': family, 'parent': aa, 'candidate': bb,
                          'delta': {name: bb[name] - aa[name] for name in ('tp', 'fp', 'fn')},
                          'added_outputs': len(additions),
                          'added_assessments': dict(Counter(row['assessment'] for row in additions)),
                          'added_same_event_redundant_fp': sum(row['same_event_redundant_fp'] for row in additions)})
    comparison = {'parent': a, 'candidate': b, 'delta': {name: b[name] - a[name] for name in ('tp', 'fp', 'fn')},
                  'added_outputs': len(added), 'added_assessments': dict(Counter(row['assessment'] for row in added_rows)),
                  'parent_unknown_excluded': parent_result['unknown_excluded_predictions'],
                  'candidate_unknown_excluded': candidate_result['unknown_excluded_predictions'],
                  'parent_partial_positive_excluded': parent_result['partial_positive_excluded_predictions'],
                  'candidate_partial_positive_excluded': candidate_result['partial_positive_excluded_predictions'],
                  'same_event_redundancy_parent': len(parent_redundant),
                  'same_event_redundancy_candidate': len(candidate_redundant),
                  'same_event_redundancy_delta': len(candidate_redundant) - len(parent_redundant),
                  'added_same_event_redundant_fp': sum(row['same_event_redundant_fp'] for row in added_rows),
                  'old_tp_to_fp': len(old_tp_to_fp),
                  'new_event_ids': sorted(set(parent_result['missed_event_ids']) - set(candidate_result['missed_event_ids'])),
                  'lost_event_ids': sorted(set(candidate_result['missed_event_ids']) - set(parent_result['missed_event_ids'])),
                  'matching_identity_may_be_ambiguous_parent': parent_result['matching']['identity_assignment_may_be_ambiguous'],
                  'matching_identity_may_be_ambiguous_candidate': candidate_result['matching']['identity_assignment_may_be_ambiguous'],
                  'per_camera_family': by_family, 'parent_per_clip': parent_result['per_clip'],
                  'candidate_per_clip': candidate_result['per_clip']}
    return comparison, {'added_outputs': added_rows, 'old_assessment_changes': old_changes, 'old_tp_to_fp': old_tp_to_fp}


def guard(comparison, gates):
    prepare.require(gates['maximum_added_false_positives'] == 0 and gates['maximum_added_same_event_redundancy'] == 0,
                    'The frozen zero-added-FP/redundancy gate cannot be relaxed')
    failures = []
    if comparison['added_assessments'].get('fp_in_evaluable_range', 0) > 0:
        failures.append('added_output_confirmed_false_positive')
    if comparison['delta']['fp'] > 0:
        failures.append('total_false_positives_increased_including_displaced_parent_outputs')
    if comparison['added_same_event_redundant_fp'] > 0 or comparison['same_event_redundancy_delta'] > 0:
        failures.append('same_event_redundancy_increased')
    return {'passed': not failures, 'failure_reasons': failures, 'maximum_added_false_positives': 0,
            'maximum_added_same_event_redundancy': 0,
            'interpretation': 'Failure rejects this fixed release rule under the frozen adoption gate; it does not imply every aggregate metric worsened.'}


def verified_sealed_inputs(prepare_run):
    prepare_run = Path(prepare_run).resolve()
    prepare.require(prepare_run.is_relative_to((prepare.HERE / 'runs').resolve()), 'Prepare seal path escapes experiment')
    seal = prepare.load(prepare_run / 'seal.json')
    prepare.require(seal['status'] == 'prepared_and_sealed_before_prediction_read' and seal['prediction_outputs_read'] is False,
                    'Preparation was not sealed before reading predictions')
    protocol_path = (prepare.HERE / seal['protocol_path']).resolve()
    prepare.require(protocol_path.is_relative_to(prepare.HERE.resolve()), 'Protocol path escapes experiment')
    prepare.require(prepare.sha(protocol_path) == seal['protocol_sha256'], 'Frozen protocol changed')
    protocol = prepare.load(protocol_path)
    prepare.require(protocol['source_inputs'] == seal['source_inputs'], 'Sealed source identity list changed')
    prepare.require(protocol['frozen_prediction_hashes'] == EXPECTED_PREDICTION_HASHES, 'Frozen parent/candidate identities changed')
    prepare.require(prepare.sha(prepare.HERE / 'code/reuse_prepare.py') == seal['prepare_code_sha256'], 'Prepare code changed after seal')
    prepare.require(seal['evaluator_sha256'] == prepare.EXPECTED_EVALUATOR, 'Evaluator differs from prepared evaluator')
    paths = prepare.verify_protocol_sources(protocol)
    for name, expected in seal['output_sha256'].items():
        path = (prepare_run / name).resolve()
        prepare.require(path.is_relative_to(prepare_run), 'Sealed artifact escapes prepare run')
        prepare.require(prepare.sha(path) == expected, 'Prepared artifact changed: ' + name)
    require_outputs = {'timeline.json', 'coverage.json', 'source_disposition.json'}
    prepare.require(set(seal['output_sha256']) == require_outputs, 'Incomplete preparation artifact seal')
    allowed_list, protected_list = prepare.load(paths['development'])['video_ids'], prepare.load(paths['protected_ids'])['video_ids']
    allowed, protected = set(allowed_list), set(protected_list)
    prepare.require(len(allowed_list) == len(allowed) == 121 and len(protected_list) == len(protected) == 33
                    and not allowed & protected, '121/33 partition changed')
    evaluator = prepare.evaluator_module()
    timeline = prepare.load(prepare_run / 'timeline.json')
    clips = evaluator.validate_timeline(timeline)
    prepare.require(set(clips) == allowed, 'Sealed timeline is not exactly allowed development121')
    native_rows = prepare.load(paths['native_index'])['clips']
    native = {row['clip_id']: row for row in native_rows}
    prepare.require(len(native_rows) == len(native) == 121 and set(native) == allowed, 'Native source scope changed')
    for vid in allowed:
        source, clip = native[vid], clips[vid]
        prepare.require(clip['media_sha256'] == source['media_sha256'] and clip['frame_count'] == source['frame_count']
                        and clip['pts_seconds'] == source['pts_seconds'] and clip['camera_family'] == source['camera_family'],
                        'Prepared native identity differs from frozen source: ' + vid)
    for relative, expected in seal['media_sha256'].items():
        path = (prepare.ROOT / relative).resolve()
        prepare.require(path.is_relative_to(paths['native_index'].parent.resolve()), 'Media seal path escapes authorized media root')
        prepare.require(prepare.sha(path) == expected, 'Prepared source media bytes changed')
    return protocol, seal, timeline, clips, allowed, protected, evaluator


def score(prepare_run, run):
    run = Path(run).resolve()
    prepare.require(run.is_relative_to((prepare.HERE / 'runs').resolve()) and run.name.startswith('reuse_'), 'Invalid evaluation run destination')
    prepare.require(not run.exists(), 'Never overwrite a prior evaluation')
    started = time.perf_counter()
    protocol, seal, timeline, clips, allowed, protected, evaluator = verified_sealed_inputs(prepare_run)
    prepare.require(protocol['evaluation']['primary'] == 'strict' and protocol['evaluation']['diagnostic_seconds'] == .040,
                    'Frozen scoring tolerances changed')
    # Authorization and all input integrity/containment checks precede evaluate.
    native = {arm: read_predictions(path, protocol['frozen_prediction_hashes'][arm], allowed, protected, clips)
              for arm, path in PREDICTION_PATHS.items()}
    parent, candidate, added = validate_parent_candidate(native['P1'], native['conditional_release'], EXPECTED_ROWS)
    prepare.require(protocol['gates']['maximum_added_false_positives'] == 0
                    and protocol['gates']['maximum_added_same_event_redundancy'] == 0, 'Adoption gate changed before scoring')
    prepare.save(run / 'input_seal.json', {'created_utc': datetime.now(timezone.utc).isoformat(),
                                         'prepare_seal_sha256': prepare.sha(Path(prepare_run) / 'seal.json'),
                                         'protocol_sha256': seal['protocol_sha256'], 'script_sha256': prepare.sha(Path(__file__)),
                                         'prediction_sha256': protocol['frozen_prediction_hashes'],
                                         'rows': {arm: len(rows) for arm, rows in native.items()},
                                         'parent_preserved': True, 'duplicate_native_frames': 0})
    results, comparisons, details = {}, {}, {}
    for arm in ('P1', 'conditional_release'):
        prepare.save(run / arm / 'native_predictions.json', native[arm])
        results[arm] = {}
        for mode, tolerance in (('strict', 0.), ('tolerance40ms', .040)):
            result = evaluator.evaluate(timeline, native[arm], tolerance)
            results[arm][mode] = result
            prepare.save(run / arm / (mode + '.json'), result)
    for mode in ('strict', 'tolerance40ms'):
        comparisons[mode], details[mode] = compare_results(results['P1'][mode], results['conditional_release'][mode], parent, added, clips)
    decision = guard(comparisons['strict'], protocol['gates'])
    prepare.save(run / 'comparison_details.json', details)
    report = {'created_utc': datetime.now(timezone.utc).isoformat(),
              'mode': 'original_completion_claim_provisional_development_temporal_evaluation',
              'prepare_seal_sha256': prepare.sha(Path(prepare_run) / 'seal.json'), 'protocol_sha256': seal['protocol_sha256'],
              'timeline_sha256': seal['output_sha256']['timeline.json'], 'script_sha256': prepare.sha(Path(__file__)),
              'evaluator_sha256': prepare.EXPECTED_EVALUATOR, 'input_hashes': protocol['frozen_prediction_hashes'],
              'videos': len(clips), 'source_frames': sum(clip['frame_count'] for clip in clips.values()),
              'coverage': results['P1']['strict']['coverage'], 'comparison': comparisons,
              'strict_adoption_guard': decision,
              'status': 'retain_offline_provisional_evidence' if decision['passed'] else 'reject_fixed_release_rule_under_zero_added_fp_guard',
              'source_declared_coverage': True, 'independently_certified_complete': False,
              'expert_ground_truth': False, 'official_score': None, 'independent_generalization': False,
              'prior_682_recall_unchanged_and_separate': True,
              'source_eligible_table_contacts': seal['summary']['accepted_by_kind'].get('table_contact', 0),
              'algorithm_or_parameters_changed': False, 'new_model_inference': 0, 'training': 0, 'ssh': 0,
              'runtime_adopted': False, 'wall_seconds': time.perf_counter() - started,
              'limits': prepare.LIMITS + ['Strict primary and fixed 40 ms diagnostic use the same frozen source coverage.',
                                         'Aggregate F1 tradeoffs do not override the predeclared zero-added-false-positive gate.'],
              'output_sha256': {path.relative_to(run).as_posix(): prepare.sha(path)
                                for path in sorted(run.rglob('*')) if path.is_file()}}
    prepare.save(run / 'report.json', report)
    prepare.save(run / 'run_status.json', {'exit_code': 0, 'completed': True, 'report_sha256': prepare.sha(run / 'report.json')})
    print(json.dumps({'status': report['status'], 'strict': comparisons['strict'], 'guard': decision}, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--prepare-run', type=Path, default=prepare.HERE / 'runs/reuse_prepare_v001')
    parser.add_argument('--run', type=Path, default=prepare.HERE / 'runs/reuse_evaluation_v001')
    parser.add_argument('--execute', action='store_true', help='Explicitly execute the frozen cached prediction comparison')
    args = parser.parse_args()
    parser.error('Scoring requires explicit --execute after protocol and prepare review') if not args.execute else score(args.prepare_run, args.run)
