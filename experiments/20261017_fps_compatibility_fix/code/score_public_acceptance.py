"""User-requested public local rescore of fixed completed outputs; no tuning."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]


def main():
    source = ROOT / 'experiments/20261017_gap_v002_submission/code/frozen_scorer.py'
    spec = importlib.util.spec_from_file_location('frozen_public_scorer', source)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    dataset = ROOT / 'participant/pingpang/public_data'
    cases = {name: EXP / 'runs/full_v001' / name for name in ('parent_A', 'candidate_A', 'candidate_B', 'parent_B')}
    cases['actual_default_cold_joint'] = EXP / 'runs/default_joint_v001/joint/pingpang'
    cases['parent_same_fresh_engine'] = EXP / 'runs/new_engine_control_v001/parent'
    output = EXP / 'analysis/public_local_scores_v001.json'
    if output.exists():
        raise FileExistsError(output)
    results = {}
    for name, folder in cases.items():
        report = scorer.evaluate(dataset / 'manifest.json', dataset / 'gt_public.jsonl',
                                 folder / 'predictions.jsonl', folder / 'run_status.json')
        results[name] = dict(scores=report['scores'], performance=report['performance'],
                             aggregate_event_metrics=report['aggregate_event_metrics'],
                             per_angle=report['per_angle'], inputs=report['inputs'], warnings=report['warnings'])
    summary = dict(scope='Public local reproduction at user request; not official hidden score',
                   scorer_source=scorer.file_provenance(source), rules=report['rules'], runs=results,
                   parameter_or_model_selection=False, confirmation_group_used=False)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf8')
    print(json.dumps({k: dict(scores=v['scores'], fps=v['performance']['primary_fps'],
                              tp=v['aggregate_event_metrics']['tp'], fp=v['aggregate_event_metrics']['fp'],
                              fn=v['aggregate_event_metrics']['fn']) for k, v in results.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
