"""Summarize fixed FRAME4 serial/overlap ABBA using existing validation and scoring."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
BUNDLE = EXP / 'runs/packet_v001/bundle'
HELPER = ROOT / 'experiments/20261103_public15_baseline/code/evaluate_public15.py'
HELPER_SHA = '7a3991bb1fd75a30d75090bf6d17752a16b08c2216e866116cbad4d2822802d7'
OLD_SCORE = ROOT / 'experiments/20261107_pose_gap_runtime/runs/public_evaluation_v001/POSE_GAP_A_public_score.json'
GT = ROOT / 'participant/pingpang/public_data/gt_public.jsonl'
sys.path.insert(0, str(BUNDLE / 'code'))
from public_heads_batch import exact, save, sha
from server_pose_overlap_batch import ARMS, OVERLAP, validate_decisions


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(run_root, output, state):
    packet = read(BUNDLE.parent / 'receipt.json')
    exact(BUNDLE / 'PAYLOAD_MANIFEST.json', packet['payload_manifest_sha256'])
    exact(BUNDLE / 'data/full_runtime_plan.json', packet['plan_sha256'])
    for row in read(BUNDLE / 'PAYLOAD_MANIFEST.json')['files']:
        if row['path'].startswith('code/'):
            exact(BUNDLE / row['path'], row['sha256'])
    plan = read(BUNDLE / 'data/full_runtime_plan.json')
    index = read(BUNDLE / 'data/native_index.json')
    require(plan['arms'] == ARMS and plan['arm_order'] == list(ARMS)
            and plan['model_runs'] == 4 and not plan['diagnostic_probe_executed']
            and plan['overlap_change'] == OVERLAP, 'Frozen scope differs')
    exact(HELPER, HELPER_SHA)
    spec = importlib.util.spec_from_file_location('reader_public_helper', HELPER)
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    scorer = helper.import_scorer()
    manifest = BUNDLE / 'input/manifest.json'
    exact(manifest, helper.MANIFEST_SHA)
    exact(GT, helper.GT_SHA)
    manifest_doc = read(manifest)
    by_id = helper.check_manifest(manifest_doc)
    batch = read(run_root / 'batch_receipt.json')
    require(batch['completed'] and batch['exit_code'] == 0 and batch['model_runs_started'] == 4
            and batch['training_runs'] == batch['scoring_runs'] == 0 and not batch['GT_read'], 'Incomplete batch')
    require([r['arm'] for r in batch['arms']] == list(ARMS), 'Actual ABBA order differs')
    commands = read(run_root / 'plan.json')['commands']
    statuses, receipts, poses, equality = {}, {}, {}, {}
    evidence = [Path(__file__), HELPER, helper.SCORER_PATH, manifest, GT,
                BUNDLE / 'PAYLOAD_MANIFEST.json', BUNDLE / 'data/full_runtime_plan.json',
                run_root / 'batch_receipt.json', run_root / 'plan.json']
    expected_bytes = (run_root / 'POSE_OLD_A/predictions.jsonl').read_bytes()
    expected_rgb = None
    for arm, actual in zip(ARMS, batch['arms']):
        folder = run_root / arm
        receipt, status = read(folder / 'arm_receipt.json'), read(folder / 'run_status.json')
        require(receipt == actual and receipt['completed'] and receipt['exit_code'] == 0
                and receipt['stop_reason'] is None, arm + ' receipt failed')
        require((folder / 'console.exit_code.txt').read_text().strip() == '0', arm + ' child failed')
        for filename, key in [('predictions.jsonl', 'predictions_sha256'), ('run_status.json', 'run_status_sha256')]:
            exact(folder / filename, receipt[key])
        require(commands[arm][commands[arm].index('--solution') + 1] == ARMS[arm], 'Wrong entrypoint')
        helper.check_status(status, by_id, scorer.load_events(folder / 'predictions.jsonl', by_id))
        require(receipt['timing'] == status['timing'] and receipt['performance'] == status['performance'], 'Timing mismatch')
        require(receipt['process_wall_seconds'] + .101 >= status['timing']['total_sec'], 'Process wall mismatch')
        require(validate_decisions(folder, index, plan, arm) == receipt['decision_validation'], 'Decision receipt mismatch')
        pose_paths = sorted((folder / 'pose_gap_v001').glob('*.json'))
        rows = [read(p) for p in pose_paths]
        configuration = status['solution_info']['pose_decode']
        require(configuration['thread_type'] == 'FRAME' and configuration['thread_count'] == 4, 'FRAME4 base differs')
        if arm.startswith('POSE_FAST'):
            overlap = status['solution_info']['pose_overlap']
            require(overlap['application_rgb_frames_bound'] == 3, 'RGB buffer bound differs')
            for row in rows:
                t = row['timing_seconds']
                require(t['producer_joined'] and t['producer_started'] == bool(row['decisions'])
                        and t['application_prefetch_frames'] == 1 and t['application_rgb_frames_bound'] == 3
                        and t['decode_rgb_seconds_semantics'] == 'producer_work_seconds_not_wall', 'Lifecycle differs')
        rgb = {(r['video_id'], d['frame_id']): (d['pts_seconds'], d['rgb_sha256'])
               for r in rows for d in r['decisions']}
        if expected_rgb is None:
            expected_rgb = rgb
        item = dict(predictions_byte_equal=(folder / 'predictions.jsonl').read_bytes() == expected_bytes,
                    target_rgb_pts_equal=rgb == expected_rgb, target_frames=len(rgb),
                    predictions_sha256=sha(folder / 'predictions.jsonl'))
        require(item == batch['reader_equivalence'][arm] and item['predictions_byte_equal']
                and item['target_rgb_pts_equal'] and item['target_frames'] == 105, 'Reader equivalence failed')
        equality[arm] = item
        statuses[arm], receipts[arm], poses[arm] = status, receipt, rows
        evidence += pose_paths + [folder / name for name in ('arm_receipt.json', 'run_status.json', 'predictions.jsonl', 'console.exit_code.txt')]
    old = read(OLD_SCORE)
    old_predictions = Path(old['inputs']['predictions']['path'])
    exact(old_predictions, old['inputs']['predictions']['sha256'])
    require(old['inputs']['manifest']['sha256'] == helper.MANIFEST_SHA
            and old['inputs']['ground_truth']['sha256'] == helper.GT_SHA, 'Old scoring inputs differ')
    reused = old_predictions.read_bytes() == expected_bytes
    evidence += [OLD_SCORE, old_predictions]
    before = {str(p.resolve()): sha(p) for p in evidence}
    save(output / 'input_seal.json', before)
    if reused:
        accuracy = old
    else:
        state['event_scoring_runs'] = 1
        save(output / 'run_status.json', state)
        accuracy = scorer.evaluate(manifest, GT, run_root / 'POSE_OLD_A/predictions.jsonl', run_root / 'POSE_OLD_A/run_status.json')
        save(output / 'shared_public_accuracy_score.json', accuracy)
    arms = {}
    stage_keys = ('base', 'pose_stage', 'decoded_frames', 'decode_rgb_seconds', 'pose_calls', 'visual_seconds', 'head_seconds')
    for arm in ARMS:
        status, receipt, rows = statuses[arm], receipts[arm], poses[arm]
        runtime = scorer.runtime_report(status, manifest_doc['videos'], accuracy['aggregate_event_metrics']['predictions'])
        require(runtime['total_score_eligible'] and runtime['complete_run_verified'], 'Scorer timing gate failed')
        points = accuracy['scores']['accuracy_out_of_75']
        arms[arm] = dict(entrypoint=ARMS[arm], official_timing=status['timing'],
            inference_fps=status['performance']['infer_fps'], including_prepare_fps=2109 / status['timing']['total_sec'],
            process_wall_seconds=receipt['process_wall_seconds'], process_wall_fps=2109 / receipt['process_wall_seconds'],
            scores=dict(accuracy_out_of_75=points, performance_out_of_25=runtime['primary_performance_points'],
                        total_out_of_100=points + runtime['primary_performance_points'],
                        conservative_total_including_prepare=points + runtime['conservative_end_to_end_performance_points']),
            pose_component_sums={k: sum(r['timing_seconds'][k] for r in rows) for k in stage_keys},
            overlap_component_sums={k: sum(r['timing_seconds'][k] for r in rows) for k in
                ('producer_decode_seconds', 'consumer_wait_seconds', 'producer_queue_wait_seconds', 'join_seconds')}
                if arm.startswith('POSE_FAST') else None,
            lifecycle=dict(all_producers_joined=all(r['timing_seconds']['producer_joined'] for r in rows),
                producer_video_count=sum(r['timing_seconds']['producer_started'] for r in rows),
                queue_capacity=1, application_rgb_frames_bound=3) if arm.startswith('POSE_FAST') else None,
            pose_deletions=sum(len(r['rejected_ids']) for r in rows),
            effective_reader_configuration=dict(frame_decoder=status['solution_info']['pose_decode'],
                overlap=status['solution_info'].get('pose_overlap')),
            per_video_decode_threads=[dict(video_id=r['video_id'], **{k: v for k, v in r['timing_seconds'].items()
                if k.startswith('decode_thread_') or k in ('application_prefetch_frames', 'application_rgb_frames_bound',
                    'full_video_rgb_cache', 'producer_started', 'producer_joined', 'decode_rgb_seconds_semantics')}) for r in rows],
            resources=receipt.get('resource_observed_peaks'))
    require(before == {str(p.resolve()): sha(p) for p in evidence}, 'Evidence changed during summary')
    report = dict(schema='pose_overlap_runtime.v1', completed=True, generated_utc=datetime.now(timezone.utc).isoformat(),
        run_root=str(run_root), arms=arms, reader_equivalence=equality,
        shared_event_metrics=accuracy['aggregate_event_metrics'], shared_per_angle=accuracy['per_angle'],
        accuracy_source=dict(reused_previous_byte_identical_output=reused, previous_score_path=str(OLD_SCORE),
            previous_score_sha256=sha(OLD_SCORE), previous_prediction_sha256=sha(old_predictions),
            event_scoring_runs=state['event_scoring_runs']),
        pair_summary={name: dict(inference_fps=[arms[name + '_' + x]['inference_fps'] for x in ('A', 'B')],
            inference_seconds=[arms[name + '_' + x]['official_timing']['infer_sec'] for x in ('A', 'B')],
            pooled_fps_from_rounded_seconds=4218 / sum(arms[name + '_' + x]['official_timing']['infer_sec'] for x in ('A', 'B')))
            for name in ('POSE_OLD', 'POSE_FAST')},
        resource_comparison={name: {key: [arms[name+'_'+x]['resources'].get(key) for x in ('A','B')]
            for key in ('process_tree_rss_mb_peak', 'device_memory_used_mb_peak', 'device_gpu_utilization_percent_peak')}
            for name in ('POSE_OLD', 'POSE_FAST')},
        evidence_seal=dict(path=str(output / 'input_seal.json'), sha256=sha(output / 'input_seal.json')),
        training_runs=0, model_runs=0, network_calls=0, protected33_used=False,
        limitations=['Exposed public15 local regression; not hidden score or independent generalization.',
            'Official infer FPS is primary; prepare/process costs are reported separately.',
            'Two repetitions characterize this batch only; rounded FPS and seconds can differ slightly.',
            'Serial decode_rgb_seconds is caller decode work; overlap decode_rgb_seconds/producer_decode_seconds is producer work, not elapsed wall.',
            'Producer decode, queue wait, consumer wait and visual compute overlap; never sum them to infer wall time. pose_stage is the measured stage wall.',
            'RSS samples cover the process tree; GPU memory/utilization samples cover the device at one-second intervals, not exact allocation maxima.'])
    save(output / 'report.json', report)
    save(EXP / 'analysis/overlap_runtime_result_v001.json', report)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=sys.argv, completed=False,
                 exit_code=1, event_scoring_runs=0, training_runs=0, model_runs=0, network_calls=0)
    try:
        report = summarize(args.run_root.resolve(), args.output.resolve(), state)
        state.update(completed=True, exit_code=0)
        print(json.dumps(dict(completed=True, arms={k: {f: v[f] for f in ('inference_fps', 'official_timing', 'scores', 'pose_component_sums', 'overlap_component_sums', 'resources')}
            for k, v in report['arms'].items()}, accuracy_source=report['accuracy_source']), ensure_ascii=False))
    except BaseException:
        state['error'] = traceback.format_exc()
        raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start)
        save(args.output / 'run_status.json', state)
        (args.output / 'exit_code.txt').write_text(str(state['exit_code']), encoding='ascii')


if __name__ == '__main__':
    main()
