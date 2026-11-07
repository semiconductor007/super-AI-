"""Score the fixed public15 ABBA runs once each, then compare saved matches."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import statistics
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
BUNDLE = EXP / 'runs/packet_v002/bundle'
HELPER = ROOT / 'experiments/20261103_public15_baseline/code/evaluate_public15.py'
HELPER_SHA = '7a3991bb1fd75a30d75090bf6d17752a16b08c2216e866116cbad4d2822802d7'
PUBLIC_GT = ROOT / 'participant/pingpang/public_data/gt_public.jsonl'
sys.path.insert(0, str(BUNDLE / 'code'))
from public_heads_batch import exact, save, sha
from server_pose_gap_batch import ARMS, validate_decisions


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def records(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def point(row, video_id=None):
    return row.get('video_id', video_id), row['frame_id'], row['x'], row['y']


def assessments(result, predictions):
    by_line = {i: point(row) for i, row in enumerate(predictions, 1)}
    events, gt_matches = {}, {}
    for video in result['per_video']:
        for match in video['matches']:
            event = by_line[match['prediction_line']]
            events[event] = dict(assessment='TP', **match)
            gt_matches[video['video_id'], match['gt_line']] = event
        for name, label in [('fp_prediction_lines', 'FP'), ('ignored_prediction_lines', 'ignored')]:
            for line in video[name]:
                events[by_line[line]] = dict(assessment=label, prediction_line=line)
    check(len(events) == len(predictions), 'Every public prediction needs one saved assessment')
    return events, gt_matches


def difference(control, candidate, control_score, candidate_score, pose_rows, gap_rows):
    original = {point(p): p for p in control}
    final = {point(p): p for p in candidate}
    before, before_gt = assessments(control_score, control)
    after, after_gt = assessments(candidate_score, candidate)
    declared_parent, rejected, accepted_gap = set(), {}, set()
    for row in pose_rows:
        vid = row['video_id']
        for decision in row['decisions']:
            k = point(decision, vid)
            declared_parent.add(k)
            if decision['reject']:
                rejected[k] = decision
    for row in gap_rows:
        accepted = set(row['accepted_ids'])
        for proposal in row['proposals']:
            if proposal['candidate_id'] in accepted:
                accepted_gap.add(point(proposal, row['video_id']))
    declared_parent |= accepted_gap
    check(set(final) == declared_parent - set(rejected), 'Pose output is not exactly parent minus rejected originals')
    check(accepted_gap <= set(final), 'A newly admitted gap was removed')
    removed, added = set(original) - set(final), set(final) - set(original)
    unchanged = set(original) & set(final)
    check(all(original[k] == final[k] for k in unchanged), 'Unchanged frame/XY output fields differ')
    rows = []
    for k, decision in sorted(rejected.items()):
        baseline = before.get(k)
        gt_key = (k[0], baseline['gt_line']) if baseline and baseline['assessment'] == 'TP' else None
        rows.append(dict(video_id=k[0], frame_id=k[1], x=k[2], y=k[3],
            candidate_id=decision['candidate_id'], probabilities=decision['probabilities'],
            has_pose=decision['has_pose'], baseline_assessment=baseline,
            gt_still_matched_after_deletion=gt_key in after_gt if gt_key else None))
    recovered = sorted(set(after_gt) - set(before_gt))
    lost = sorted(set(before_gt) - set(after_gt))
    rematched = [dict(video_id=k[0], gt_line=k[1], before=before_gt[k], after=after_gt[k])
                 for k in sorted(set(before_gt) & set(after_gt)) if before_gt[k] != after_gt[k]]
    return dict(control_parent_frame_xy_identical=set(original) == declared_parent,
        candidate_exact_parent_minus_pose_rejections=True,gaps_all_preserved=True,
        original_count=len(control),candidate_count=len(candidate),added_count=len(added),removed_count=len(removed),
        changed_unaffected_records=0,admitted_gap_count=len(accepted_gap),
        pose_rejected_count=len(rejected),
        rejected_baseline_categories=dict(Counter(r['baseline_assessment']['assessment']
            if r['baseline_assessment'] else 'absent_from_control' for r in rows)),
        observed_event_delta={k:candidate_score['aggregate_event_metrics'][k]-control_score['aggregate_event_metrics'][k]
                              for k in ('tp','fp','fn','ignored_predictions')},
        recovered_gt=recovered,lost_gt=lost,rematched_gt=rematched,
        removed_outputs=[dict(output=original[k],assessment=before[k]) for k in sorted(removed)],
        added_outputs=[dict(output=final[k],assessment=after[k]) for k in sorted(added)],
        pose_deletions=rows,
        scope='Saved frozen scorer outcomes only; pose hit probability is not verified visual cause')


def summarize(run_root, output, state):
    packet = read(BUNDLE.parent / 'receipt.json')
    exact(BUNDLE / 'PAYLOAD_MANIFEST.json', packet['payload_manifest_sha256'])
    exact(BUNDLE / 'data/full_runtime_plan.json', packet['plan_sha256'])
    for entry in read(BUNDLE / 'PAYLOAD_MANIFEST.json')['files']:
        if entry['path'].startswith('code/'):
            exact(BUNDLE / entry['path'], entry['sha256'])
    plan = read(BUNDLE / 'data/full_runtime_plan.json')
    index = read(BUNDLE / 'data/native_index.json')
    check(plan['arms'] == ARMS and plan['arm_order'] == list(ARMS) and plan['model_runs'] == 4,
          'Fixed ABBA plan differs')
    exact(HELPER, HELPER_SHA)
    spec = importlib.util.spec_from_file_location('pose_gap_public_helper', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    scorer = helper.import_scorer()
    manifest = BUNDLE / 'input/manifest.json'
    exact(manifest, helper.MANIFEST_SHA)
    exact(PUBLIC_GT, helper.GT_SHA)
    by_id = helper.check_manifest(read(manifest))
    batch = read(run_root / 'batch_receipt.json')
    check(batch['completed'] and batch['exit_code'] == 0 and batch['model_runs_started'] == 4,
          'Four public runs have not completed')
    check(batch['training_runs'] == batch['scoring_runs'] == 0 and not batch['GT_read'], 'Server batch scope differs')
    check([r['arm'] for r in batch['arms']] == list(ARMS), 'Actual ABBA order differs')
    commands = read(run_root / 'plan.json')['commands']
    receipts, statuses, predictions, pose_rows, gap_rows = {}, {}, {}, {}, {}
    evidence = [Path(__file__),HELPER,helper.SCORER_PATH,manifest,PUBLIC_GT,
                BUNDLE/'PAYLOAD_MANIFEST.json',BUNDLE/'data/full_runtime_plan.json',
                BUNDLE/'code/server_pose_gap_batch.py',run_root/'batch_receipt.json',run_root/'plan.json']
    for arm, actual in zip(ARMS, batch['arms']):
        folder = run_root / arm
        receipt, status = read(folder/'arm_receipt.json'),read(folder/'run_status.json')
        check(receipt == actual and receipt['completed'] and receipt['exit_code'] == 0
              and receipt['stop_reason'] is None, arm+' completion differs')
        check((folder/'console.exit_code.txt').read_text(encoding='ascii').strip() == '0',arm+' child failed')
        exact(folder/'predictions.jsonl',receipt['predictions_sha256'])
        exact(folder/'run_status.json',receipt['run_status_sha256'])
        check(commands[arm][commands[arm].index('--solution')+1] == ARMS[arm],arm+' entrypoint differs')
        helper.check_status(status,by_id,scorer.load_events(folder/'predictions.jsonl',by_id))
        check(receipt['timing'] == status['timing'] and receipt['performance'] == status['performance'],arm+' timing differs')
        check(receipt['process_wall_seconds']+.101 >= status['timing']['total_sec'],arm+' wall time differs')
        check(validate_decisions(folder,index,plan,arm) == receipt['decision_validation'],arm+' decision receipts differ')
        receipts[arm],statuses[arm],predictions[arm] = receipt,status,records(folder/'predictions.jsonl')
        pose_paths = sorted((folder/'pose_gap_v001').glob('*.json'))
        gap_paths = sorted((folder/'masked_gap_v001').glob('*.json'))
        pose_rows[arm],gap_rows[arm] = [read(p) for p in pose_paths],[read(p) for p in gap_paths]
        evidence.extend(pose_paths+gap_paths+sorted((folder/'dense_context_union').glob('*.json')))
        evidence.extend(folder/name for name in ('arm_receipt.json','run_status.json','predictions.jsonl','console.exit_code.txt'))
    before = {str(p.resolve()):sha(p) for p in evidence}
    save(output/'input_seal.json',dict(passed=True,evidence_sha256=before))
    results = {}
    for arm in ARMS:
        state['scoring_runs'] += 1
        save(output/'run_status.json',state)
        result = scorer.evaluate(manifest,PUBLIC_GT,run_root/arm/'predictions.jsonl',run_root/arm/'run_status.json')
        save(output/(arm+'_public_score.json'),result)
        check(result['performance']['complete_run_verified'],arm+' scorer completion differs')
        results[arm] = result
    check(before == {str(p.resolve()):sha(p) for p in evidence},'Inputs changed during evaluation')
    differences = {suffix:difference(predictions['MASKED_GAP_'+suffix],predictions['POSE_GAP_'+suffix],
            results['MASKED_GAP_'+suffix],results['POSE_GAP_'+suffix],pose_rows['POSE_GAP_'+suffix],gap_rows['POSE_GAP_'+suffix])
        for suffix in ('A','B')}
    save(output/'event_differences.json',differences)
    repeated = {}
    for name in ('MASKED_GAP','POSE_GAP'):
        a,b = name+'_A',name+'_B'
        repeated[name] = dict(predictions_byte_equal=(run_root/a/'predictions.jsonl').read_bytes()==(run_root/b/'predictions.jsonl').read_bytes(),
            predictions_records_equal=predictions[a]==predictions[b],
            event_metrics_equal=results[a]['aggregate_event_metrics']==results[b]['aggregate_event_metrics'],
            inference_fps=[statuses[x]['performance']['infer_fps'] for x in (a,b)],
            inference_seconds=[statuses[x]['timing']['infer_sec'] for x in (a,b)],
            prepare_seconds=[statuses[x]['timing']['prepare_sec'] for x in (a,b)],
            mean_inference_fps=statistics.fmean(statuses[x]['performance']['infer_fps'] for x in (a,b)),
            pooled_inference_fps_from_rounded_seconds=2*2109/sum(statuses[x]['timing']['infer_sec'] for x in (a,b)))
    arms = {}
    for arm in ARMS:
        timing = statuses[arm]['timing']
        component_keys = ('base','pose_stage','decoded_frames','decode_rgb_seconds','pose_calls','visual_seconds','head_seconds')
        arms[arm] = dict(entrypoint=ARMS[arm],event_metrics=results[arm]['aggregate_event_metrics'],
            scores=results[arm]['scores'],per_angle=results[arm]['per_angle'],
            performance=results[arm]['performance'],official_timing=timing,
            inference_fps=statuses[arm]['performance']['infer_fps'],
            including_prepare_fps=2109/timing['total_sec'],process_wall_seconds=receipts[arm]['process_wall_seconds'],
            process_wall_fps=2109/receipts[arm]['process_wall_seconds'],
            resources=receipts[arm].get('resource_observed_peaks'),
            matched_errors=helper.error_summary(results[arm]),
            pose_component_sums={k:sum(r['timing_seconds'][k] for r in pose_rows[arm]) for k in component_keys} if pose_rows[arm] else None,
            pose_deletions=sum(len(r['rejected_ids']) for r in pose_rows[arm]),
            gap_proposals=sum(len(r['proposals']) for r in gap_rows[arm]),
            admitted_gaps=sum(r['added_event_count'] for r in gap_rows[arm]))
    summary = dict(schema='pose_gap_public_runtime.v1',completed=True,generated_utc=datetime.now(timezone.utc).isoformat(),
        arms=arms,repeated_runs=repeated,event_difference_summary={s:{k:v for k,v in d.items()
            if k not in ('removed_outputs','added_outputs','pose_deletions','rematched_gt')} for s,d in differences.items()},
        event_differences_path=str((output/'event_differences.json').resolve()),
        scoring_runs=state['scoring_runs'],training_runs=0,model_runs=0,network_calls=0,protected33_used=False,
        evidence_sha256=before,limitations=[
            'Exposed public15 local regression, not hidden score or independent generalization.',
            'Frozen frame+XY matching, ignore assumption, angle aggregation and 75+25 formulas unchanged.',
            'Two runs per version quantify this batch variation only; no statistical speed guarantee.',
            'Pose receipts give predicted class probabilities, not verified visual causes.',
            'Pose_stage includes its components; do not add them twice. Official infer includes final writes.',
            'Including-prepare and process FPS are cost diagnostics, distinct from primary inference speed score.'])
    save(output/'report.json',summary)
    save(EXP/'analysis/public_runtime_result_v001.json',summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root',type=Path,required=True,help='Collected runtime_and_channels_v001/public15 directory')
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    start = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,completed=False,
        exit_code=1,scoring_runs=0,training_runs=0,model_runs=0,network_calls=0)
    try:
        report = summarize(args.run_root.resolve(),args.output.resolve(),state)
        state.update(completed=True,exit_code=0)
        print(json.dumps(dict(arms=report['arms'],repeated_runs=report['repeated_runs'],
            event_difference_summary=report['event_difference_summary']),ensure_ascii=False))
    except BaseException:
        state['error'] = traceback.format_exc()
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start)
        save(args.output/'run_status.json',state)
        (args.output/'exit_code.txt').write_text(str(state['exit_code']),encoding='ascii')


if __name__ == '__main__':
    main()
