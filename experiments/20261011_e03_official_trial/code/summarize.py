"""Summarize the predeclared 2x3 public-development comparison, not adoption."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--experiment', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    rows = []
    baseline = None
    for variant in ('S', 'R'):
        for threshold in (3, 6, 12):
            run = args.experiment/f'runs/{variant.lower()}_fixed{threshold}'
            comp = read(run/'comparison.json')
            status = read(run/'run_status.json')
            config = read(run/'effective_config.json')
            assert status['status'] == 'ok' and status['exit_code'] == 0
            assert config['config']['variant'] == variant
            assert config['config']['change_threshold'] == threshold
            if baseline is None:
                baseline = comp['reports']['B0']
            assert comp['reports']['B0'] == baseline
            result = comp['reports']['E03_'+variant]
            pred = run/f'E03_{variant}/predictions.jsonl'
            rows.append(dict(variant=variant, threshold=threshold, run=str(run),
                aggregate=result['aggregate'], per_angle=result['per_angle'],
                accuracy_out_of_75=result['accuracy_out_of_75'], accuracy_delta=comp['accuracy_delta'],
                gained_gt=comp['gained_gt'], lost_gt=comp['lost_gt'],
                started_at=status['started_at'], finished_at=status['finished_at'], exit_code=status['exit_code'],
                predictions_sha256=sha(pred), effective_config_sha256=sha(run/'effective_config.json'),
                comparison_sha256=sha(run/'comparison.json')))
    best = max(rows, key=lambda r:r['accuracy_out_of_75'])
    assert best['accuracy_out_of_75'] < baseline['accuracy_out_of_75']
    output = dict(scope='Official public15 cached-event development comparison',
        baseline=baseline, trials=rows, public_development_parameter_comparison=True,
        predeclared_variants=['S','R'], predeclared_thresholds=[3,6,12],
        historical_run_parameter_search_false_means_no_search_within_one_run=True,
        selected_for_adoption=None, best_on_development=dict(variant=best['variant'], threshold=best['threshold']),
        decision='Keep original official B0. No S/R replacement qualifies. Stop this local replacement trial.',
        new_training_runs=0, new_GPU_inference_runs=0, server_access=False,
        full_inference_fps=None, total_out_of_100=None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('method TP FP FN accuracy/75 delta gained lost')
    b = baseline
    print(f"B0 {b['aggregate']['tp']} {b['aggregate']['fp']} {b['aggregate']['fn']} {b['accuracy_out_of_75']:.6f} 0 - -")
    for r in rows:
        a=r['aggregate']
        print(f"{r['variant']}{r['threshold']} {a['tp']} {a['fp']} {a['fn']} {r['accuracy_out_of_75']:.6f} {r['accuracy_delta']:.6f} {r['gained_gt']} {r['lost_gt']}")


if __name__ == '__main__':
    main()
