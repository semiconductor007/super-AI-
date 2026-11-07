"""One fixed pose/table intersection score and existing channel/table comparison."""
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
POSE = ROOT/'experiments/20261107_gap_coordinate_frontend/runs/pose_gap_v001'
TABLE = ROOT/'experiments/20261108_table_prior_potential/runs/table_prediction_evaluation_v001'
GAP = ROOT/'experiments/20261107_masked_gap_decision/runs/lofo_v001'
HELPER = ROOT/'experiments/20261107_gap_coordinate_frontend/code/evaluate_frozen_pose_gap.py'
spec = importlib.util.spec_from_file_location('consolidation_existing_metrics', HELPER)
h = importlib.util.module_from_spec(spec)
spec.loader.exec_module(h)
read, sha, save, require = h.read, h.sha, h.save, h.require


def key(row):
    return (row.get('clip_id', row.get('video_id')), row.get('native_frame_id', row.get('frame_id')),
            row['pts_seconds'], row['x'], row['y'])


def table_rows(path):
    return [dict(e, clip_id=v['video_id'], native_frame_id=e['frame_id']) for v in read(path) for e in v['events']]


def validate_score(score, rows, allowed):
    require(score['eligible_positive_events'] == 680, 'Different event evaluation scope')
    require({r['clip_id'] for r in score['event_outcomes']} <= allowed, 'Unexpected video in old score')
    require(Counter(map(key, score['event_outcomes'])) == Counter(map(key, rows)), 'Score/output identity differs')


def compare(before, after):
    result = h.compare(after, before)
    old, new = h.hit_ids(before), h.hit_ids(after)
    result.update(recovered_event_ids=sorted(new-old), lost_event_ids=sorted(old-new))
    result['source_changes'] = dict(
        improved=sum(r['delta']['f1'] > 1e-12 for r in result['per_camera_family']),
        declined=sum(r['delta']['f1'] < -1e-12 for r in result['per_camera_family']),
        same=sum(abs(r['delta']['f1']) <= 1e-12 for r in result['per_camera_family']))
    old_outputs = {key(r):r['assessment'] for r in before['event_outcomes']}
    new_outputs = {key(r):r['assessment'] for r in after['event_outcomes']}
    result['removed_output_assessments'] = dict(Counter(old_outputs[k] for k in old_outputs.keys()-new_outputs.keys()))
    result['added_output_assessments'] = dict(Counter(new_outputs[k] for k in new_outputs.keys()-old_outputs.keys()))
    return result


def main():
    out = EXP/'runs/cache_comparison_v002'
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), completed=False, exit_code=1,
        scoring_runs=0, training_runs=0, model_forwards=0, network_calls=0, protected33_used=False)
    try:
        protocol = read(EXP/'protocol_v001.json')
        require(sha(h.TIMELINE) == protocol['timeline_sha256'] == h.TIMELINE_SHA
            and sha(h.SCORER) == protocol['scorer_sha256'] == h.SCORER_SHA, 'Frozen evaluation changed')
        whitelist = ROOT/'experiments/20261102_research_foundation/data/development_videos.json'
        allowed = set(read(whitelist)['video_ids'])
        require(len(allowed) == 121, 'Expected development121')
        table_seal, pose_report = read(TABLE/'prediction_seal.json'), read(POSE/'report.json')
        files = [Path(__file__), EXP/'protocol_v001.json', HELPER, h.TIMELINE, h.SCORER, whitelist,
                 TABLE/'prediction_seal.json', TABLE/'report.json', POSE/'input_seal.json', POSE/'report.json',
                 POSE/'predictions.json', POSE/'strict.json', GAP/'predictions.json',
                 GAP/'predictions_by_video.json', GAP/'strict.json']
        require(sha(POSE/'predictions.json') == pose_report['predictions_sha256']
                and sha(POSE/'strict.json') == pose_report['strict_sha256'], 'Fixed pose outputs changed')
        parent = read(GAP/'predictions.json')
        pose = read(POSE/'predictions.json')
        rows = {'MASKED':parent, 'MASKED_POSE':pose}
        for name, branch in [('MASKED_TABLE','MASKED'),('CHANNEL_TABLE','CHANNEL')]:
            pred = TABLE/'LOFO'/branch/'predictions_by_video.json'
            require(sha(pred) == table_seal['prediction_sha256']['LOFO/'+branch], 'Fixed table outputs changed')
            require(len(read(pred)) == 121 and {v['video_id'] for v in read(pred)} == allowed,
                    'Table branch video membership differs')
            rows[name] = table_rows(pred)
            files += [pred, TABLE/'LOFO'/branch/'strict.json']
        for group in rows.values():
            require({r['clip_id'] for r in group} <= allowed and len(set(map(key, group))) == len(group),
                    'Non-development or duplicate event')
        parent_keys, pose_keys = set(map(key, parent)), set(map(key, pose))
        table_keys = set(map(key, rows['MASKED_TABLE']))
        require(len(parent) == 799 and len(pose) == 756 and pose_keys <= parent_keys
                and table_keys <= parent_keys, 'Pose and table do not filter the same fixed MASKED parent')
        pose_seal = read(POSE/'input_seal.json')
        relative_parent = (GAP/'predictions.json').relative_to(ROOT).as_posix()
        relative_grouped = (GAP/'predictions_by_video.json').relative_to(ROOT).as_posix()
        require(sha(GAP/'predictions.json') == pose_seal['source_sha256'][relative_parent]
                and sha(GAP/'predictions_by_video.json') == table_seal['input_sha256'][relative_grouped]
                and Counter(map(key, parent)) == Counter(map(key, table_rows(GAP/'predictions_by_video.json'))),
                'Parent provenance differs')
        combined = [r for r in rows['MASKED_TABLE'] if key(r) in pose_keys]
        require(set(map(key, combined)) == table_keys & pose_keys, 'Not the exact frozen filter intersection')
        save(out/'MASKED_TABLE_POSE/predictions.json', combined)
        inputs = {p.relative_to(ROOT).as_posix():sha(p) for p in files}
        save(out/'prediction_seal.json', dict(input_sha256=inputs,
            combined_predictions_sha256=sha(out/'MASKED_TABLE_POSE/predictions.json'),
            sealed_before_timeline_parse=True, scoring_runs_planned=1,
            placement='two fixed post-gates, no new coordinates or re-admission',
            pose_deletions=len(parent_keys-pose_keys), table_deletions=len(parent_keys-table_keys),
            common_deletions=len((parent_keys-pose_keys)&(parent_keys-table_keys)),
            pose_additional_deletions=len(table_keys-pose_keys)))
        score_paths = {'MASKED':GAP/'strict.json', 'MASKED_POSE':POSE/'strict.json',
                      'MASKED_TABLE':TABLE/'LOFO/MASKED/strict.json', 'CHANNEL_TABLE':TABLE/'LOFO/CHANNEL/strict.json'}
        scores = {n:read(p) for n,p in score_paths.items()}
        for n,s in scores.items():
            validate_score(s, rows[n], allowed)
        require(read(TABLE/'report.json')['evaluator_sha256'] == h.SCORER_SHA, 'Old table scorer differs')
        spec = importlib.util.spec_from_file_location('consolidation_fixed_scorer', h.SCORER)
        scorer = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(scorer)
        timeline = read(h.TIMELINE)
        require(set(scorer.validate_timeline(timeline)) == allowed, 'Timeline outside development121')
        state['scoring_runs'] = 1
        result = scorer.evaluate(timeline, combined, 0.0)
        validate_score(result, combined, allowed)
        save(out/'MASKED_TABLE_POSE/strict.json', result)
        scores['MASKED_TABLE_POSE'] = result
        report = dict(schema='branch_consolidation_cache_result.v1',
            summaries={n:h.compact(s) for n,s in scores.items()},
            comparisons={n+'_vs_MASKED_TABLE':compare(scores['MASKED_TABLE'], scores[n])
                for n in ('CHANNEL_TABLE','MASKED_TABLE_POSE')},
            pose_combo_vs_pose=compare(scores['MASKED_POSE'], result),
            scoring_runs=1, historical_score_replays=0, training_runs=0, model_forwards=0,
            protected33_used=False, public15_used=False, source_sha256=inputs,
            seconds=time.perf_counter()-start,
            limitations='Repeatedly used source-held-out121 temporal comparison, not independent or XY/FPS evaluation. Hit differences follow fixed matching; they do not by themselves identify visual causes.')
        save(out/'report.json', report)
        save(EXP/'analysis/cache_result_v001.json', report)
        state.update(completed=True, exit_code=0)
        print(json.dumps(dict(results={n:s['metrics_on_evaluable_regions'] for n,s in scores.items()},
            comparisons={n:{k:r[k] for k in ('delta','recovered_events','lost_events','source_changes')}
                for n,r in report['comparisons'].items()}), ensure_ascii=False))
    except Exception:
        state['error'] = traceback.format_exc()
        raise
    finally:
        state['seconds'] = time.perf_counter()-start
        save(out/'run_status.json', state)
        (out/'exit_code.txt').write_text(str(state['exit_code'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
