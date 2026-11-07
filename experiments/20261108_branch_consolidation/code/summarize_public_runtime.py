"""Summarize fixed MASKED_TABLE/CHANNEL_TABLE ABBA with the existing public scorer."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
ORDER = ['MASKED_TABLE_A', 'CHANNEL_TABLE_A', 'CHANNEL_TABLE_B', 'MASKED_TABLE_B']


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=EXP/'runs/public_summary_v001')
    args = parser.parse_args()
    args.run_root, args.output = args.run_root.resolve(), args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    previous = load_module('branch_public_existing_summary', ROOT/
        'experiments/20261108_channel_event_adaptation/code/summarize_channel_runtime.py')
    read, save, sha, require = previous.read, previous.save, previous.sha, previous.require
    started = time.perf_counter()
    state = dict(completed=False, exit_code=1, event_scoring_runs=0, training_runs=0,
                 model_runs=0, network_calls=0, protected33_used=False, public15_used=True)
    try:
        previous.exact(previous.HELPER, previous.HELPER_SHA)
        helper = load_module('branch_public_fixed_scoring', previous.HELPER)
        scorer = helper.import_scorer()
        bundle = EXP/'runs/packet_v001/bundle'
        packet = read(bundle.parent/'receipt.json')
        plan_path = bundle/'data/full_runtime_plan.json'
        previous.exact(plan_path, packet['plan_sha256'])
        plan = read(plan_path)
        require(plan['arm_order'] == ORDER and list(plan['arms']) == ORDER, 'Frozen ABBA differs')
        manifest, gt = bundle/'input/manifest.json', previous.GT
        previous.exact(manifest, helper.MANIFEST_SHA)
        previous.exact(gt, helper.GT_SHA)
        manifest_doc = read(manifest)
        by_id = helper.check_manifest(manifest_doc)
        batch = read(args.run_root/'batch_receipt.json')
        require(batch['completed'] and batch['exit_code'] == 0 and batch['model_runs_started'] == 4
                and batch['training_runs'] == batch['scoring_runs'] == 0 and not batch['GT_read']
                and not batch['protected33_used'] and [r['arm'] for r in batch['arms']] == ORDER,
                'Incomplete or different ABBA')
        runtime_path = args.run_root/'branch_abba_check.json'
        runtime = read(runtime_path)
        repeats = {name: runtime['arms'][name+'_A']['predictions_sha256'] ==
                   runtime['arms'][name+'_B']['predictions_sha256'] for name in ('MASKED_TABLE', 'CHANNEL_TABLE')}
        require(runtime['schema'] == 'branch_public_abba_runtime.v1' and runtime['scoring_runs'] == 0
                and runtime['repeated_outputs_equal'] == repeats and all(repeats.values()),
                'Output repetitions differ')
        commands = read(args.run_root/'plan.json')['commands']
        evidence = [Path(__file__), Path(previous.__file__), previous.HELPER, helper.SCORER_PATH,
                    manifest, gt, plan_path, bundle.parent/'receipt.json',
                    args.run_root/'batch_receipt.json', args.run_root/'plan.json', runtime_path]
        rows, statuses, receipts = {}, {}, {}
        for arm, actual in zip(ORDER, batch['arms']):
            folder = args.run_root/arm
            status, receipt = read(folder/'run_status.json'), read(folder/'arm_receipt.json')
            require(receipt == actual and receipt['completed'] and receipt['exit_code'] == 0
                    and receipt['stop_reason'] is None, arm+' completion differs')
            previous.exact(folder/'predictions.jsonl', receipt['predictions_sha256'])
            previous.exact(folder/'run_status.json', receipt['run_status_sha256'])
            require(commands[arm][commands[arm].index('--solution')+1] == plan['arms'][arm],
                    arm+' entrypoint differs')
            helper.check_status(status, by_id, scorer.load_events(folder/'predictions.jsonl', by_id))
            decision, cost = receipt['decision_validation'], runtime['arms'][arm]
            expected_parent = 'channel_adaptation_v001' if arm.startswith('CHANNEL_') else 'masked_gap_v001'
            require(decision['parent'] == expected_parent
                    and cost['predictions_sha256'] == receipt['predictions_sha256']
                    and cost['inference_fps'] == receipt['performance']['infer_fps'] == status['performance']['infer_fps']
                    and cost['official_timing'] == receipt['timing'] == status['timing']
                    and cost['process_wall_seconds'] == receipt['process_wall_seconds']
                    and cost['resources'] == receipt['resource_observed_peaks']
                    and cost['table_stage_sums'] == decision['table_stage_sums']
                    and cost['table_prepare_seconds'] == decision['table_prepare_seconds'], arm+' runtime receipt differs')
            rows[arm], statuses[arm], receipts[arm] = previous.lines(folder/'predictions.jsonl'), status, receipt
            evidence += [folder/name for name in ('predictions.jsonl', 'run_status.json', 'arm_receipt.json')]
        previous.exact(runtime_path, receipts[ORDER[-1]]['decision_validation']['abba_check']['sha256'])
        inputs = {str(p):sha(p) for p in evidence}
        save(args.output/'input_seal.json', inputs)
        scores, unique, arms = {}, {}, {}
        for arm in ORDER:
            folder, status = args.run_root/arm, statuses[arm]
            digest = receipts[arm]['predictions_sha256']
            if digest not in unique:
                state['event_scoring_runs'] += 1
                save(args.output/'run_status.json', state)
                score = scorer.evaluate(manifest, gt, folder/'predictions.jsonl', folder/'run_status.json')
                require(score['performance']['complete_run_verified'], 'Incomplete scored run')
                score_path = args.output/(arm+'_public_score.json')
                save(score_path, score)
                unique[digest] = score, arm, score_path
            score, source_arm, score_path = unique[digest]
            scores[arm] = score
            cost = scorer.runtime_report(status, manifest_doc['videos'], score['aggregate_event_metrics']['predictions'])
            require(cost['complete_run_verified'] and cost['total_score_eligible'], arm+' timing gate failed')
            accuracy = score['scores']['accuracy_out_of_75']
            arms[arm] = dict(entrypoint=plan['arms'][arm], metrics=score['aggregate_event_metrics'],
                per_angle=score['per_angle'], matched_coordinate_and_frame_errors=helper.error_summary(score),
                accuracy_out_of_75=accuracy, speed_out_of_25=cost['primary_performance_points'],
                local_total=accuracy+cost['primary_performance_points'], performance=cost,
                completeness=status['totals'],
                accuracy_source=dict(source_arm=source_arm, reused_byte_identical_output=source_arm != arm,
                    score_path=str(score_path), score_sha256=sha(score_path)), **runtime['arms'][arm])
        difference = previous.event_difference(rows[ORDER[0]], rows[ORDER[1]], scores[ORDER[0]], scores[ORDER[1]])
        save(args.output/'event_difference.json', difference)
        require(inputs == {str(p):sha(p) for p in evidence}, 'Evidence changed during summary')
        report = dict(schema='branch_consolidation_public15_result.v1', completed=True,
            run_root=str(args.run_root), arm_order=ORDER, arms=arms, repeated_outputs_equal=repeats,
            comparison='CHANNEL_TABLE minus MASKED_TABLE; byte-identical repetitions share event comparison',
            difference_summary={k:difference[k] for k in ('common_exact_outputs', 'added_outputs', 'removed_outputs',
                'added_outcomes', 'removed_outcomes', 'common_matched_gt', 'recovered_valid_gt', 'lost_valid_gt',
                'same_frame_xy_changes')},
            inputs=inputs, event_scoring_runs=state['event_scoring_runs'],
            scope='Exposed public15 local score and measured complete inference FPS, not independent or hidden results',
            protected33_used=False, training_runs=0, new_model_runs=0, network_calls=0,
            limitations=['Byte-identical outputs share accuracy evaluation; speed points use each arm actual status.',
                'Two runtime repetitions; GPU/RSS are sampled peaks. Table timers are nested and cannot be added together.',
                'XY errors describe fixed matched pairs only; event differences do not establish visual error causes.'])
        save(args.output/'report.json', report)
        state.update(completed=True, exit_code=0)
        print(json.dumps(dict(arms={a:{k:v[k] for k in ('metrics', 'inference_fps', 'local_total')} for a,v in arms.items()},
            difference=report['difference_summary'], scoring_runs=state['event_scoring_runs']), ensure_ascii=False))
    except Exception:
        state['error'] = traceback.format_exc()
        raise
    finally:
        state['seconds'] = time.perf_counter()-started
        save(args.output/'run_status.json', state)
        (args.output/'exit_code.txt').write_text(str(state['exit_code'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
