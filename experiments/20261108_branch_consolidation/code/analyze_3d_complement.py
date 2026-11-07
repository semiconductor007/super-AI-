"""Intersect existing development121 GT matches; never invoke a model or scorer."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
OLD = ROOT / 'experiments/20261106_streaming_3d_restore/runs/cached_fusion_v002'
GEO = ROOT / 'experiments/20261107_geometry_decision_rethink/runs/geometry_prototype_v002'
TABLE = ROOT / 'experiments/20261108_table_prior_potential/runs/table_prediction_evaluation_v001'
TIMELINE = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/training/timeline.json'
SCORER = ROOT / 'experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py'
ALLOW = ROOT / 'experiments/20261102_research_foundation/data/development_videos.json'
BASE = ROOT / 'experiments/20261105_coverage_aware_events/runs/lofo_v001/evaluation/window_dense_union/strict.json'
INPUTS = {}


def sha(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    INPUTS[path.relative_to(ROOT).as_posix()] = digest
    return digest


def read(path):
    sha(path)
    return json.loads(path.read_text(encoding='utf-8-sig'))


def key(path):
    return path.relative_to(ROOT).as_posix()


def identity(row):
    return (row.get('clip_id', row.get('video_id')), row['frame_id'], row['pts_seconds'], row['x'], row['y'])


def main():
    allowed = read(ALLOW)['video_ids']
    assert len(allowed) == len(set(allowed)) == 121
    timeline = read(TIMELINE)
    assert {c['clip_id'] for c in timeline['clips']} == set(allowed)
    gt = {e['event_id']: dict(video_id=c['clip_id'], family=c['camera_family'],
                             frame_interval=e['frame_interval'], pts_interval_seconds=e['pts_interval_seconds'])
          for c in timeline['clips'] for e in c['events'] if e['kind'] == 'table_contact'}
    assert len(gt) == 680
    old_report, geo_report = read(OLD / 'report.json'), read(GEO / 'report.json')
    old_seal, table_seal, table_report = read(OLD / 'input_seal.json'), read(TABLE / 'prediction_seal.json'), read(TABLE / 'report.json')
    scorer_sha, timeline_sha, allow_sha = sha(SCORER), sha(TIMELINE), sha(ALLOW)
    assert old_report['evaluator_sha256'] == geo_report['input_sha256']['scorer'] == table_report['evaluator_sha256'] == scorer_sha
    assert table_seal['source_sha256'][key(SCORER)] == scorer_sha
    assert old_report['timeline_sha256'] == geo_report['input_sha256']['timeline'] == table_seal['input_sha256'][key(TIMELINE)] == timeline_sha
    assert old_seal['inputs'][key(ALLOW)] == table_seal['input_sha256'][key(ALLOW)] == allow_sha
    assert old_report['input_seal_sha256'] == sha(OLD / 'input_seal.json')
    assert geo_report['input_sha256']['old2d'] == old_seal['inputs'][key(BASE)] == sha(BASE)
    assert geo_report['input_sha256']['old3d'] == sha(OLD / 'strict.json')
    scores = {
        'OLD_2D': read(BASE), 'STREAMING_3D': read(OLD / 'strict.json'),
        'GEOMETRY_141': read(GEO / 'strict.json'),
        'MASKED_TABLE': read(TABLE / 'LOFO/MASKED/strict.json'),
        'CHANNEL_TABLE': read(TABLE / 'LOFO/CHANNEL/strict.json'),
    }
    hits = {}
    for name, score in scores.items():
        assert score['schema'] == scores['OLD_2D']['schema']
        assert score['tolerance_seconds'] == 0 and score['eligible_positive_events'] == 680
        assert {v['clip_id'] for v in score['per_clip']} == set(allowed)
        assert score['coverage'] == scores['OLD_2D']['coverage']
        pairs = score['matching']['pairs']
        hits[name] = {p['event_id'] for p in pairs}
        assert len(hits[name]) == len(pairs) == score['metrics_on_evaluable_regions']['tp']
        assert not hits[name] & set(score['missed_event_ids'])
        assert hits[name] | set(score['missed_event_ids']) == set(gt) == set(score['matching']['adjacency'])
        assert all(e['clip_id'] in allowed for e in score['event_outcomes'])
    # Existing saved outputs are matched to their existing scored identities only.
    prediction_refs = {
        'STREAMING_3D': (OLD / 'predictions.json', old_report['predictions_sha256']),
        'GEOMETRY_141': (GEO / 'predictions.json', geo_report['prediction_sha256']),
        'MASKED_TABLE': (TABLE / 'LOFO/MASKED/predictions_by_video.json', table_seal['prediction_sha256']['LOFO/MASKED']),
        'CHANNEL_TABLE': (TABLE / 'LOFO/CHANNEL/predictions_by_video.json', table_seal['prediction_sha256']['LOFO/CHANNEL']),
    }
    for name, (path, expected_sha) in prediction_refs.items():
        assert sha(path) == expected_sha
        rows = read(path)
        if name.endswith('_TABLE'):
            assert {v['video_id'] for v in rows} == set(allowed)
            rows = [dict(clip_id=v['video_id'], **e) for v in rows for e in v['events']]
        assert Counter(identity(r) for r in rows) == Counter(identity(r) for r in scores[name]['event_outcomes'])
    assert hits['STREAMING_3D'] - hits['OLD_2D'] == set(old_report['comparison']['recovered_event_ids'])
    assert hits['GEOMETRY_141'] - hits['OLD_2D'] == set(geo_report['recovered_vs_2d'])
    assert not hits['OLD_2D'] - hits['STREAMING_3D'] and not hits['OLD_2D'] - hits['GEOMETRY_141']
    current = ['MASKED_TABLE', 'CHANNEL_TABLE']
    compared = {}
    for old in ['STREAMING_3D', 'GEOMETRY_141']:
        recovery = hits[old] - hits['OLD_2D']
        comparisons = {}
        for target in current + ['EITHER_CURRENT_CHAIN']:
            targets = current if target == 'EITHER_CURRENT_CHAIN' else [target]
            target_hits = set().union(*(hits[t] for t in targets))
            unique_all, unique_recovery = hits[old] - target_hits, recovery - target_hits
            # The relevant misses have no edges in the already-saved matching graph:
            # their apparent absence is not just an alternative assignment of IDs.
            assert all(not scores[t]['matching']['adjacency'][eid] for t in targets for eid in unique_all)
            comparisons[target] = dict(
                old_complete_chain_unique_hits=len(unique_all),
                from_old_two_d_hits=len(unique_all & hits['OLD_2D']),
                genuine_old_three_d_recoveries_still_missing=len(unique_recovery),
                remaining_three_d_source_counts=dict(sorted(Counter(gt[e]['family'] for e in unique_recovery).items())),
                remaining_three_d_event_ids=sorted(unique_recovery),
                old_complete_chain_unique_source_counts=dict(sorted(Counter(gt[e]['family'] for e in unique_all).items())),
                current_hits_missing_from_old_complete_chain=len(target_hits - hits[old]),
                current_adjacency_empty_for_all_old_unique_hits=True,
            )
        compared[old] = dict(existing_metrics=scores[old]['metrics_on_evaluable_regions'],
                            original_recoveries_vs_old_2d=len(recovery),
                            original_fp_delta_vs_old_2d=scores[old]['metrics_on_evaluable_regions']['fp'] - scores['OLD_2D']['metrics_on_evaluable_regions']['fp'],
                            comparisons=comparisons)
    common_missing = (hits['STREAMING_3D'] - hits['OLD_2D']) - hits['MASKED_TABLE'] - hits['CHANNEL_TABLE']
    residual = []
    for eid in sorted(common_missing):
        row = dict(event_id=eid, **gt[eid], geometry_141_also_hits=eid in hits['GEOMETRY_141'])
        for name in ['STREAMING_3D', 'GEOMETRY_141']:
            pair = next((p for p in scores[name]['matching']['pairs'] if p['event_id'] == eid), None)
            if pair:
                event = next(e for e in scores[name]['event_outcomes'] if e['prediction_id'] == pair['prediction_id'])
                row[name.lower() + '_existing_match'] = {k: event[k] for k in ('frame_id', 'pts_seconds', 'x', 'y')}
        residual.append(row)
    # Use only historic timing fields, not public labels or public score outputs.
    runtime_path = ROOT / 'experiments/20261106_streaming_3d_restore/analysis/server_summary_v001.json'
    fast_path = ROOT / 'experiments/20261107_geometry_consistency_speed/analysis/speed_server_results_v001.json'
    runtime, fast = read(runtime_path), read(fast_path)
    costs = {}
    for label, source in [('original_3d_batch', runtime), ('table_fast_batch', fast)]:
        costs[label] = {scope: {arm: dict(infer_seconds=v['timing']['infer_sec'], prepare_seconds=v['timing']['prepare_sec'],
                                             infer_fps=v['performance']['infer_fps'], frames=v['performance']['total_frames'])
                                     for arm, v in details['arms'].items()}
                        for scope, details in source['scopes'].items()}
    costs['limits'] = ['Historical complete inference on the former dense+window chain; not a measurement of current MASKED_TABLE/CHANNEL_TABLE plus 3D.',
                      'One fixed-order run per arm; 50.0 FPS is rounded and not proof of stable speed or spare budget.',
                      'Public15 GPU decode and fixed10 CPU decode are separate scopes. No public GT file is read or used.',
                      'The 141-parameter geometry model remains a cache prototype, with no deployed full-video cost measurement.']
    result = dict(
        schema='branch_consolidation.three_d_complement.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        scope=dict(videos=121, eligible_gt_events=680, new_training=0, new_model_forward=0, new_scoring=0,
                   ssh=0, protected33_used=False, public_gt_used=False, historic_runtime_scalar_fields_used=True),
        verification=dict(same_current_whitelist=True, same_scorer_sha256=scorer_sha, same_timeline_sha256=timeline_sha,
                          same_680_gt_id_universe=True, same_full_coverage_regions=True, zero_time_tolerance=True,
                          existing_predictions_match_scored_identities=True, relevant_misses_have_no_matching_edges=True),
        current_metrics={k:scores[k]['metrics_on_evaluable_regions'] for k in current},
        original_two_d_metrics=scores['OLD_2D']['metrics_on_evaluable_regions'], old_candidates=compared,
        residual_events_missed_by_both_current_chains=residual, historic_complete_runtime=costs,
        decision=dict(status='park_one_3d_geometry_branch',
            reason='Only 7 original 3D recoveries remain outside both current hit sets, concentrated in 2 sources; 141 retains 5. Historic 3D/141 added 58/22 FP over their former 2D parent and complete 3D incurred substantial runtime. This supports lower priority, not proof of no possible gain.',
            preserve='Keep table_fast_v001 as the complete runnable engineering base, streaming_3d_v001 as its old control and geometry_141 as cache evidence; do not turn them into separate active tasks.',
            pause='No further fits, full inference, threshold search or deployment of geometry_141 as part of this consolidation.',
            reopen_condition='Reopen only for an explicit bounded mechanism addressing the known FP-versus-recall and runtime costs, with a predeclared same-input current-chain comparison; residual event count alone is insufficient.'),
        not_measured=['No current MASKED_TABLE+3D or CHANNEL_TABLE+3D combination was run or scored.',
                      'The union of existing hit IDs is an evidence inventory, not a runnable ensemble score, guaranteed recall gain, or theoretical bound.',
                      'Historic complete-chain FP totals are not the added FP cost of a future new combination.',
                      'All accuracy evidence is repeatedly used source-held-out development data, not independent or hidden evaluation.'],
        input_sha256=INPUTS, script_sha256=sha(Path(__file__)))
    output = EXP / 'analysis/three_d_complement_v001.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({'output':str(output), 'verification':result['verification'],
                      'remaining_old_three_d_beyond_both':len(common_missing),
                      'remaining_geometry141_beyond_both':sum(r['geometry_141_also_hits'] for r in residual)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
