"""Freeze the only candidate, input hashes and effect gates before execution."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
WORKSPACE = HERE.parents[1]
OLD = HERE.parent / '20261102_p1_time_selection'
FOUNDATION = HERE.parent / '20261102_research_foundation'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    paths = {
        'development': FOUNDATION / 'data/development_videos.json',
        'protected_ids': FOUNDATION / 'data/protected_videos.json',
        'policy': FOUNDATION / 'data/data_policy.json',
        'manifest': FOUNDATION / 'cache/native121/manifest.json',
        'native_index': FOUNDATION / 'cache/native121/native_index.json',
        'raw_ball': FOUNDATION / 'cache/server_native121_evidence_v001/S1/probe_raw_ball.jsonl',
        'parent_predictions': FOUNDATION / 'cache/server_native121_evidence_v001/S1/predictions.jsonl',
        'first_candidates': OLD / 'runs/selection_audit_v001/qualifying_candidates.json',
        'parent_audit_code': OLD / 'code/selection_audit_v001.py',
        'p1_entry': FOUNDATION / 'versions/v001/participant/pingpang/participant/p1_entry.py',
        'runtime_manifest': FOUNDATION / 'versions/v001/runtime_manifest.json',
        'known_evaluator': FOUNDATION / 'code/evaluation_known_events.py',
        'label_gate': FOUNDATION / 'code/data_inventory.py',
        'labels': WORKSPACE / '04_训练集事件标注_154段.json',
        'timeline_native15': OLD / 'runs/coverage_mapping_v001/timeline_native15_original_ids.json',
        'timeline_intersection4': OLD / 'runs/coverage_mapping_v001/timeline_preselected19_intersection4_original_ids.json',
        'timeline_evaluator': OLD / 'runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py',
        'timeline_adapter': OLD / 'code/coverage_evaluate_fixed_scope.py',
        'proposal': OLD / 'analysis/next_contact_mechanism_proposal.md',
        'pre_run_record': HERE / '实验记录.md',
        'rule_code': HERE / 'code/release_rule.py',
    }
    plan = {'schema': 'close-contact-release-v001', 'frozen_utc': datetime.now(timezone.utc).isoformat(),
        'candidate_count': 1, 'scope': '121 development; frozen raw detections; complete P1 replay and one finish',
        'algorithm': 'first-qualified original-amplitude minimum-gap candidate; strict same vx sign; exactly one per parent blocker',
        'native_source_frame': 'input_frame-1 once, never clamp support frames',
        'lifecycle': '2 future qualified observations in process; 1 in finish; complete-video offline grouping',
        'parent_path': 'unchanged; additional events never update last_emit or create new windows',
        'thresholds': {'parent_min_gap_frames': 10, 'confidence': .75, 'fall_px': 2, 'rise_px': 1,
                       'horizontal_sign': 'both strict positive or both strict negative; no magnitude threshold'},
        'gates': {'parent_exact_outputs': 799, 'exact_first_candidates': 921, 'minimum_gaining_families': 2,
                  'fixed_scopes': ['native15', 'preselected19_intersection4'], 'maximum_added_fp_each_scope': 0,
                  'maximum_added_same_event_redundancy_each_scope': 0, 'require_any_new_tp_in_fixed_scopes': True,
                  'unreviewed_added_outputs': 'inconclusive even if partial scopes pass',
                  'no_rule_or_scope_tuning_after_results': True},
        'sources': {name: {'path': path.relative_to(WORKSPACE).as_posix(), 'sha256': sha(path)}
                    for name, path in paths.items()},
        'limits': ['Not full-video 121 F1 or independent generalization.',
                   'No online fixed-latency guarantee. No runtime, model, training or SSH changes.',
                   'Visual four-pair audit is diagnostic only; never changes these gates or GT.']}
    prior = HERE / 'analysis/protocol_v002.json'
    plan['supersedes_protocol_sha256'] = sha(prior)
    plan['pre_execution_implementation_correction'] = (
        'Synthetic nonfinite time-difference counterexample abstains before division; '
        'previous NaN confidence and nonfinite velocity corrections retained. No real candidate run or label scoring yet; '
        'all selection rules and acceptance gates unchanged.')
    target = HERE / 'analysis/protocol_v003.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(plan, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({'protocol': str(target), 'sha256': sha(target), 'candidate_has_run': False}))


if __name__ == '__main__':
    main()
