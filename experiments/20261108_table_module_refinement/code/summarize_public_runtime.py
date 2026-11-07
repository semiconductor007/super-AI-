"""Summarize the finished ABBA using existing fixed public scoring and event diff."""
import argparse
import importlib.util
import json
from pathlib import Path
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=EXP/'runs/public_summary_v001')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    previous = load_module('table_public_existing_summary', ROOT/
        'experiments/20261108_channel_event_adaptation/code/summarize_channel_runtime.py')
    read, save, sha, require = previous.read, previous.save, previous.sha, previous.require
    started = time.perf_counter()
    state = dict(completed=False, exit_code=1, event_scoring_runs=0, training_runs=0,
                 model_runs=0, protected33_used=False, public15_used=True)
    try:
        previous.exact(previous.HELPER, previous.HELPER_SHA)
        helper = load_module('table_public_fixed_scoring', previous.HELPER)
        scorer = helper.import_scorer()
        bundle = EXP/'runs/public_packet_original_v001/bundle'
        manifest, gt = bundle/'input/manifest.json', previous.GT
        previous.exact(manifest, helper.MANIFEST_SHA)
        previous.exact(gt, helper.GT_SHA)
        batch = read(args.run_root/'batch_receipt.json')
        order = ['MASKED_A','TABLE_A','TABLE_B','MASKED_B']
        require(batch['completed'] and batch['exit_code'] == 0 and batch['model_runs_started'] == 4
                and [r['arm'] for r in batch['arms']] == order, 'Incomplete or different ABBA')
        runtime = read(args.run_root/'table_abba_check.json')
        require(all(runtime['repeat_predictions_byte_equal'].values())
                and all(runtime['parent_output_identity'].values()), 'Output repetitions or parent differ')
        inputs, scores, unique, arms = {}, {}, {}, {}
        rows = {}
        for arm in order:
            folder = args.run_root/arm
            status, receipt = read(folder/'run_status.json'), read(folder/'arm_receipt.json')
            previous.exact(folder/'predictions.jsonl', receipt['predictions_sha256'])
            previous.exact(folder/'run_status.json', receipt['run_status_sha256'])
            digest = sha(folder/'predictions.jsonl')
            rows[arm] = previous.lines(folder/'predictions.jsonl')
            if digest not in unique:
                state['event_scoring_runs'] += 1
                save(args.output/'run_status.json', state)
                unique[digest] = scorer.evaluate(manifest, gt, folder/'predictions.jsonl', folder/'run_status.json')
                require(unique[digest]['performance']['complete_run_verified'], 'Incomplete scored run')
                save(args.output/(arm+'_public_score.json'), unique[digest])
            score = scores[arm] = unique[digest]
            cost = scorer.runtime_report(status, read(manifest)['videos'], score['aggregate_event_metrics']['predictions'])
            accuracy = score['scores']['accuracy_out_of_75']
            arms[arm] = dict(metrics=score['aggregate_event_metrics'], per_angle=score['per_angle'],
                accuracy_out_of_75=accuracy, speed_out_of_25=cost['primary_performance_points'],
                local_total=accuracy+cost['primary_performance_points'], **runtime['arms'][arm])
            inputs[str(folder/'predictions.jsonl')] = digest
            inputs[str(folder/'run_status.json')] = sha(folder/'run_status.json')
        difference = previous.event_difference(rows['MASKED_A'], rows['TABLE_A'], scores['MASKED_A'], scores['TABLE_A'])
        save(args.output/'event_difference.json', difference)
        inputs.update({str(p):sha(p) for p in (Path(__file__), Path(previous.__file__), previous.HELPER,
            helper.SCORER_PATH, manifest, gt, args.run_root/'batch_receipt.json', args.run_root/'table_abba_check.json')})
        report = dict(schema='table_guard_public15_result.v1', completed=True, arms=arms,
            repeat_predictions_byte_equal=runtime['repeat_predictions_byte_equal'],
            parent_output_identity=runtime['parent_output_identity'],
            difference_summary={k:difference[k] for k in ('common_exact_outputs','added_outputs','removed_outputs',
                'added_outcomes','removed_outcomes','common_matched_gt','lost_valid_gt','same_frame_xy_changes')},
            inputs=inputs, event_scoring_runs=state['event_scoring_runs'],
            scope='Exposed public15 local score and measured complete inference FPS, not independent or hidden results',
            protected33_used=False, training_runs=0, new_model_runs=0,
            limitations='Two runtime repetitions; GPU/RSS are sampled peaks. Table timers are nested and cannot be added together.')
        save(args.output/'report.json', report)
        state.update(completed=True, exit_code=0)
        print(json.dumps(dict(arms={a:{k:v[k] for k in ('metrics','inference_fps','local_total')} for a,v in arms.items()},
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
