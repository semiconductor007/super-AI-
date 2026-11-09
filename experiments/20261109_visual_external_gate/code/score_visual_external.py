"""Compare the frozen visual shortlist with the existing external130 control."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
EXP = Path(__file__).resolve().parents[1]
EXTERNAL = EXP.parent / '20261109_external130_fixed_comparison'
ORIGINAL_SCORER = EXTERNAL / 'code/score_external130.py'
BASE = (EXTERNAL / 'runs/server_external130_runtime_v001/collection_20261109T103234392234Z'
        / 'extracted/runs/external130_v001/CHANNEL_TABLE')
BASE_SEAL = EXTERNAL / 'runs/scores_v001/CHANNEL_TABLE/input_seal.json'
BASE_SEAL_SHA = 'a8e0360a6e4fbe661a0092dd900c688145710f184d81cd3cf58b51c0c9144d46'
BASE_SCORE_SHA = '2b604307b94d079ee721e6c349d47bf0e39be14396efc7bb66e86cdfab6b1eae'
BASE_EXECUTION_SHA = '3bc7f7e760491f6d14979c6c6881299419129233416d5ca66cc447feba8740e7'
LABEL_RECEIPT_SHA = '7069b25786490e8ec6939f84c5d2e85b66fe8d42b2803a7ea4531d7151c99e40'
SCORER_SHA = '48778c115d818be0568362ca12600c8545dee28bb48c4525855694e2f21e512b'
ENGINE_SHA = 'dfd9c512c85d8f7ef43fff5040187a01e098ee27c330f887b83d8768a6f4786e'
MEDIA_SHA = 'f418db1650d5a03efc6fe3cd7f00454292c4725b0137e8d17d192e45877eaae7'
VISUAL_SHA = '5cb7d622872a6ec1e26c48d15f9e573fafb59fa483dd3da4c6a1a7608c69fa5b'
BASE_ENTRY = 'participant.table_guard_v001.channel_solution:Solution'
VISUAL_ENTRY = 'participant.channel_visual_shortlist_v001.solution:Solution'
METRICS = ('representative_time', 'representative_spatiotemporal')
RUN_FILES = ('predictions.jsonl', 'run_status.json', 'exit_code.txt', 'execution.json')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_scorer():
    require(hashlib.sha256(ORIGINAL_SCORER.read_bytes()).hexdigest() == SCORER_SHA,
            'Original scorer bytes changed')
    spec = importlib.util.spec_from_file_location('frozen_external_scorer', ORIGINAL_SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    return scorer


def verify_base(scorer):
    require(scorer.sha(BASE_SEAL) == BASE_SEAL_SHA, 'Frozen baseline seal changed')
    seal = scorer.read_json(BASE_SEAL)
    require(seal['arm'] == 'CHANNEL_TABLE' and seal['labels_receipt_sha256'] == LABEL_RECEIPT_SHA,
            'Frozen baseline identity changed')
    hashes = seal['input_sha256']
    score_path = BASE_SEAL.with_name('comparison.json')
    require(scorer.sha(score_path) == BASE_SCORE_SHA, 'Frozen baseline score changed')
    scores = scorer.read_json(score_path)
    require(scores['metadata'] == seal, 'Frozen baseline scores and seal disagree')
    return ({'predictions.jsonl': hashes['predictions'], 'run_status.json': hashes['run_status'],
             'exit_code.txt': hashes['exit_code'], 'execution.json': BASE_EXECUTION_SHA}, scores['results'])


def verify_candidate(scorer, run, arm):
    receipt = scorer.read_json(run / 'batch_receipt.json')
    require(receipt['completed'] is True and receipt['exit_code'] == 0,
            'Candidate batch did not complete successfully')
    require(receipt['engine_sha256'] == ENGINE_SHA, 'Unexpected candidate engine')
    matches = [record for record in receipt['arms'] if record['arm'] == 'VISUAL_SHORTLIST']
    require(len(matches) == 1 and matches[0]['entrypoint'] == VISUAL_ENTRY
            and matches[0]['exit_code'] == 0 and not matches[0].get('stop_reason'),
            'Expected one successful sealed visual arm')
    require(arm.is_dir(), 'Missing visual output directory')
    files = matches[0]['files']
    require(all(name in files for name in ('predictions.jsonl', 'run_status.json')),
            'Candidate output hashes are missing')
    return files, scorer.sha(run / 'batch_receipt.json')


def evaluate(scorer, package, wrapper, engine, folder, entry, expected, frozen_scores=None):
    files = {name: scorer.sha(folder / name) for name in RUN_FILES}
    require(all(files[name] == digest for name, digest in expected.items()),
            f'{entry} output hash differs from the frozen receipt')
    execution = scorer.read_json(folder / 'execution.json')
    command = execution['command']
    decoder = command[command.index('--decoder') + 1]
    require(execution['entrypoint'] == entry and execution['engine_sha256'] == ENGINE_SHA
            and execution['input_manifest_sha256'] == MEDIA_SHA and decoder == 'gpu',
            f'{entry} input, engine, or GPU decoder identity differs')
    status = scorer.read_json(folder / 'run_status.json')
    predictions = scorer.read_predictions(folder / 'predictions.jsonl')
    completion = scorer.check_complete_run(status, predictions, package['manifest'],
                                           int((folder / 'exit_code.txt').read_text(encoding='utf-8-sig').strip()))
    require(status['solution_info']['backend'] == 'tensorrt_cached'
            and status['timing']['engine_build_sec'] == 0
            and not any(row.get('cpu_fallback') for row in status['videos']),
            f'{entry} used a different runtime or decoder fallback')
    fps = status['performance']['infer_fps']
    require(type(fps) in (int, float) and math.isfinite(fps) and fps > 0, 'Invalid measured inference FPS')
    visual = None
    if entry == VISUAL_ENTRY:
        require(status['solution_info']['channel_visual_shortlist']['model_sha256'] == VISUAL_SHA,
                'Unexpected loaded visual head')
        rows = [scorer.read_json(folder / 'channel_adaptation_v001' / f"{row['video_id']}.json")
                ['original_support']['visual_shortlist'] for row in status['videos']]
        visual = {'fallback_videos': sum(bool(row['fallback']) for row in rows),
                  **{key: sum(row[key] for row in rows)
                     for key in ('shortlisted', 'candidates', 'rgb_seconds', 'head_seconds')}}
    comparisons = frozen_scores
    if comparisons is None:
        engine.validate_data(package['manifest'], package['annotations'], predictions)
        _, comparisons = scorer.evaluate_frozen(package, wrapper, predictions)
    require(files == {name: scorer.sha(folder / name) for name in RUN_FILES},
            f'{entry} outputs changed during evaluation')
    return comparisons, {'entrypoint': entry, 'files_sha256': files, 'completion': completion,
                         'visual': visual}


def summarize(comparisons):
    return {policy: {scope: {metric: {key: scores[metric][key] for key in
                                     ('micro', 'source_group_macro', 'GT_provenance_recall_only')}
                              for metric in METRICS} for scope, scores in scopes.items()}
            for policy, scopes in comparisons.items()}


def compare(candidate, baseline):
    differences = {}
    for metric in METRICS:
        row = candidate[metric]['micro']
        control = baseline[metric]['micro']
        require(row['scored_events'] == control['scored_events'], 'Scoring denominators differ')
        delta = {name: row[name] - control[name] for name in ('TP', 'FP', 'FN', 'F1')}
        macro = candidate[metric]['source_group_macro']['F1'] - baseline[metric]['source_group_macro']['F1']
        differences[metric] = {'candidate': row, 'baseline': control, 'delta': delta, 'macro_F1_delta': macro}
    return differences


def score(run, output, self_check=False):
    scorer = load_scorer()
    require(scorer.sha(EXTERNAL / 'analysis/labels_v006_receipt.json') == LABEL_RECEIPT_SHA,
            'External label receipt changed')
    output = output.resolve()
    require(output.is_relative_to(EXP / 'runs') and not output.exists(),
            'Use a fresh output directory below this experiment’s runs folder')
    base_hashes, base_scores = verify_base(scorer)
    if self_check:
        arm, entry, arm_hashes, receipt_sha = BASE, BASE_ENTRY, base_hashes, None
    else:
        run = run.resolve()
        arm, entry = run / 'VISUAL_SHORTLIST', VISUAL_ENTRY
        arm_hashes, receipt_sha = verify_candidate(scorer, run, arm)
    package, wrapper, engine, _ = scorer.verified_package()
    baseline, base_info = evaluate(scorer, package, wrapper, engine, BASE, BASE_ENTRY, base_hashes, base_scores)
    candidate, candidate_info = evaluate(scorer, package, wrapper, engine, arm, entry, arm_hashes)
    control, challenger = baseline['safe']['all130_diagnostic'], candidate['safe']['all130_diagnostic']
    require([control[m]['micro']['F1'] for m in METRICS] == [2 * 673 / (2 * 673 + 196 + 140),
                                                            2 * 630 / (2 * 630 + 227 + 158)],
            'Frozen CHANNEL scores did not reproduce')
    if self_check:
        require(candidate == baseline, 'Baseline-to-baseline results differ')
    differences = compare(challenger, control)
    report = {'scope': 'v006 external130 reference labels, safe ±1 frame and optional 50px',
              'baseline_self_check': self_check, 'baseline': base_info, 'candidate': candidate_info,
              'candidate_batch_receipt_sha256': receipt_sha, 'labels_receipt_sha256': LABEL_RECEIPT_SHA,
              'same_engine_input_manifest': {'engine_sha256': ENGINE_SHA, 'manifest_sha256': MEDIA_SHA},
              'external_gate_pass': not self_check and all(row['delta']['F1'] > 0 for row in differences.values()),
              'safe_all130': differences, 'baseline_breakdowns': summarize(baseline),
              'candidate_breakdowns': summarize(candidate), 'not_official_score': True}
    output.mkdir(parents=True, exist_ok=False)
    scorer.write_new(output / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path, help='Directory containing batch receipt and VISUAL_SHORTLIST outputs')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--check-baseline', action='store_true', help='Compare sealed CHANNEL outputs against themselves')
    args = parser.parse_args()
    if args.check_baseline == bool(args.run_root):
        parser.error('Provide either --run-root or --check-baseline')
    result = score(args.run_root, args.output, args.check_baseline)
    print(json.dumps(result['safe_all130'], ensure_ascii=False))


if __name__ == '__main__':
    main()
