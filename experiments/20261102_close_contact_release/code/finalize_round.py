"""Reconcile frozen receipts, partial coverage and the predeclared decision."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WORKSPACE = HERE.parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    paths = {'protocol': HERE / 'analysis/protocol_v003.json',
             'known_events': HERE / 'analysis/release_result_v001.json',
             'continuous': HERE / 'analysis/coverage_result_v001.json',
             'synthetic_checks': HERE / 'runs/rule_checks_protocol_v003/result.json',
             'visual': HERE / 'analysis/visual_close_pairs_v001.json'}
    protocol, result, coverage, checks = [load(paths[k]) for k in
        ('protocol', 'known_events', 'continuous', 'synthetic_checks')]
    assert result['protocol_sha256'] == sha(paths['protocol'])
    for name, source in protocol['sources'].items():
        path = (HERE / 'runs/release_v001/record_before_run.md' if name == 'pre_run_record'
                else WORKSPACE / source['path'])
        assert sha(path) == source['sha256'], name
    assert checks['passed'] == checks['total'] == 32
    assert checks['rule_sha256'] == result['rule_sha256'] == sha(HERE / 'code/release_rule.py')
    assert result['runner_sha256'] == sha(HERE / 'code/run_release.py')
    for name, expected in result['outputs'].items():
        assert sha(HERE / 'runs/release_v001' / name) == expected, name
    for name, expected in coverage['inputs'].items():
        assert sha(WORKSPACE / name) == expected, name
    for name, expected in coverage['output_hashes'].items():
        assert sha(HERE / name) == expected, name
    assert coverage['script_sha256'] == sha(HERE / 'code/coverage_compare_v001.py')
    assert coverage['parent_outputs_preserved_exactly_including_xy']
    assert result['parent_exact'] == coverage['parent_rows'] == 799
    assert result['prediction_count'] == coverage['candidate_rows'] == 855
    assert result['added_count'] == coverage['added_rows'] == 56
    scopes = {name: detail['strict'] for name, detail in coverage['scopes'].items()}
    scope_gate = (all(row['delta']['fp'] <= 0 and row['same_event_redundancy_delta'] <= 0
                      for row in scopes.values()) and any(row['delta']['tp'] > 0 for row in scopes.values()))
    assert scope_gate == coverage['fixed_coverage_gates_pass'] is True
    growing = [r['family'] for r in result['source_group_changes'] if r['covered_change'] > 0]
    assert len(growing) >= protocol['gates']['minimum_gaining_families']
    assert not [r for r in result['source_group_changes'] if r['covered_change'] < 0]
    # Intersection4 is a subset of native15; never add their coverage counts.
    primary = scopes['native15']
    unresolved = primary['added_predictions_outside_this_scope'] + primary['added_assessment_counts']['unknown_excluded']
    assert unresolved == 54 and coverage['unreviewed_additions_remain_inconclusive']
    decision = {'created_utc': datetime.now(timezone.utc).isoformat(),
        'decision': 'evidence_insufficient_keep_candidate_offline',
        'algorithm_adopted': False, 'runtime_changed': False,
        'current_runtime': 'participant.p1_pts_parallel:Solution',
        'current_runtime_manifest_sha256': '74d465cc083efbecc7ac9715468b00592db7c42533bba9cb301ad8b997e19962',
        'candidate': 'close_contact_release_v001', 'candidate_runs': 1,
        'implementation_gate': True, 'known_event_source_group_gate': True,
        'fixed_partial_coverage_gate': scope_gate,
        'source_groups_with_gain': growing,
        'known_event_coverage': {'denominator': 682, 'parent': 500, 'candidate': 522},
        'added_predictions': {'total': 56, 'tp_in_fixed_continuous_scope': 2,
                              'unknown_in_scope': 3, 'outside_fixed_scope': 51},
        'reason': 'Only two additions have evaluable continuous-label support; 54 remain unjudged by that coverage. '
                  'The frozen protocol forbids adoption from partial-scope pass alone.',
        'scope_results': {name: {'parent': row['arms']['parent']['metrics'],
                                'candidate': row['arms']['candidate']['metrics'], 'delta': row['delta']}
                          for name, row in scopes.items()},
        'next': 'Keep this rule frozen. Expand continuous event/negative/unknown coverage using the preselected19 '
                'queue, before using prediction differences; separately predeclare any further validation '
                'or implementation round. Do not tune cooldown constants or claim full121 F1.',
        'model_calls': 0, 'training': 0, 'ssh': 0, 'protected_label_records_parsed': 0,
        'artifacts': {name: {'path': path.relative_to(WORKSPACE).as_posix(), 'sha256': sha(path)}
                      for name, path in paths.items()}, 'finalizer_sha256': sha(Path(__file__))}
    target = HERE / 'analysis/decision_v001.json'
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(decision, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps({'decision': decision['decision'], 'sha256': sha(target),
                      'all_recorded_hashes_verified': True, 'gaining_families': len(growing)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
