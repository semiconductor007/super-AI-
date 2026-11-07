"""Score the seven frozen completed runs once, using the unchanged native-time evaluator.

No fitting, thresholds, frame shifts, new candidate choices or coordinate score.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
DATA = EXP / 'runs/data_v001'
SCORER = ROOT / 'experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py'
SCORER_SHA = '051d42a6f1e6a0b4c9a69310b63b443f7aac123c744f83ea1f0f42bf9e9846d3'
CANDIDATES_SHA = '1aef0f824610fb5136da4ffdd7a600c1dce6cddf8e19df273722860f987cae14'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def source_metrics(scorer, timeline, result):
    groups = {c['clip_id']: c['source_group'] for c in timeline['clips']}
    rows = []
    for group in sorted(set(groups.values())):
        subset = [r for r in result['per_clip'] if groups[r['clip_id']] == group]
        rows.append(dict(source_group=group, video_count=len(subset),
            **scorer.metric(*(sum(r[k] for r in subset) for k in ('tp', 'fp', 'fn')))))
    return rows


def prepare(bundle):
    require(sha(EXP / 'candidates_v001.json') == CANDIDATES_SHA, 'Frozen seven candidates changed')
    require(sha(SCORER) == SCORER_SHA, 'Frozen evaluator changed')
    inventory = read(bundle / 'PAYLOAD_MANIFEST.json')
    for row in inventory['files']:
        if row['path'].startswith('code/'):
            require(sha(bundle / row['path']) == row['sha256'], 'Packet helper changed: ' + row['path'])
    sys.path.insert(0, str(bundle / 'code'))
    runner = module('fixed33_frozen_runner', bundle / 'code/run_fixed33_batch.py')
    candidates, manifest = runner.load_contract(bundle)
    require(sha(bundle / 'candidates_v001.json') == CANDIDATES_SHA, 'Packet candidate identity differs')
    timeline_path = DATA / 'evaluation/timeline.json'
    receipt = read(EXP / 'analysis/data_preparation_v001.json')
    # Prepared local data are sealed before any predictions are read.
    require(sha(timeline_path) == receipt['timeline_sha256'], 'Prepared timeline changed')
    require(sha(DATA / 'data_manifest.json') == sha(bundle / 'data_manifest.json'), 'Runtime data differ')
    timeline = read(timeline_path)
    scorer = module('fixed33_frozen_scorer', SCORER)
    clips = scorer.validate_timeline(timeline)
    require(set(clips) == set(manifest['video_ids']), 'Timeline/runtime video IDs differ')
    for row in manifest['clips']:
        require(clips[row['video_id']]['frame_count'] == row['frame_count'], 'Native frame counts differ')
    return runner, candidates, manifest, timeline, scorer


def summarize(bundle, run, output, state):
    runner, candidates, manifest, timeline, scorer = prepare(bundle)
    clips = {c['clip_id']: c for c in timeline['clips']}
    names = [a['name'] for a in candidates['arms']]
    # Validate all seven before scoring any, preventing partial-score-driven additions.
    batch = read(run / 'batch_receipt.json')
    plan = read(run / 'plan.json')
    commands = read(run / 'commands.json')
    require(batch['completed'] is True and batch['exit_code'] == 0 and batch['model_runs_started'] == 7,
            'Seven-arm batch is not complete')
    require(batch['post_runtime_hashes_verified'] is True and batch['post_media_hashes_verified'] is True,
            'Post-run frozen runtime/media hashes were not verified')
    require([r['arm'] for r in batch['arms']] == names and plan['arm_order'] == names, 'Actual arm order differs')
    require(batch['plan_sha256'] == sha(run / 'plan.json') and
            batch['commands_sha256'] == sha(run / 'commands.json'), 'Batch plan/commands changed')
    for document in (plan, batch):
        require(document['candidates_sha256'] == CANDIDATES_SHA and
                document['data_manifest_sha256'] == sha(bundle / 'data_manifest.json'), 'Batch identity differs')
    checked = {}
    for arm, actual in zip(candidates['arms'], batch['arms']):
        folder = run / arm['name']
        checked[arm['name']] = runner.validate_arm_output(folder, manifest)
        execution = read(folder / 'execution.json')
        for key in ('entrypoint', 'environment_set', 'clear_environment_exact', 'clear_environment_prefixes', 'prelude'):
            require(execution[key] == arm[key] == commands[arm['name']][key], 'Actual runtime setting differs: ' + key)
        require(execution['candidates_sha256'] == CANDIDATES_SHA and
                execution['input_manifest_sha256'] == manifest['manifest_sha256'], 'Arm input identity differs')
        process = read(folder / 'console.process.json')
        invoked = read(folder / 'console.command.json')
        require(execution['command'] == commands[arm['name']]['command'] == invoked['command'] and
                invoked['cwd'] == execution['runtime'], 'Invoked command/cwd differs')
        for evidence in (actual, process):
            require(evidence['exit_code'] == 0 and not evidence['stop_reason'], 'Actual inference process failed')
        require(actual['pid'] == process['pid'] == int((folder / 'console.pid').read_text().strip()),
                'Child process identity differs')
        require((folder / 'console.exit_code.txt').read_text().strip() == '0', 'Child exit code differs')
        require(checked[arm['name']] == actual['validation'], 'Collected output/validation differs')
    report = dict(candidate_manifest_sha256=CANDIDATES_SHA, timeline_sha256=sha(DATA / 'evaluation/timeline.json'),
        evaluator_sha256=SCORER_SHA, fixed_arm_order=names, arms={}, training_runs=0,
        parameter_changes=0, competition_score=None, xy_score=None, independent_blind_test=False)
    full = {}
    for arm in names:
        folder = run / arm
        rows = []
        for line in (folder / 'predictions.jsonl').read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            p = json.loads(line)
            cid, frame = p['video_id'], p['frame_id']
            rows.append(dict(clip_id=cid, native_frame_id=frame, pts_seconds=clips[cid]['pts_seconds'][frame],
                             x=p['x'], y=p['y']))
        save(output / arm / 'native_events.json', rows)
        full[arm] = {}
        actual = next(r for r in batch['arms'] if r['arm'] == arm)
        report['arms'][arm] = dict(runtime=checked[arm], process=read(folder / 'console.process.json'),
                                 predictions_sha256=sha(folder / 'predictions.jsonl'))
        for label, tolerance in [('strict', 0.0), ('tolerance40ms', 0.040)]:
            result = scorer.evaluate(timeline, rows, tolerance)
            state['scoring_runs'] += 1
            full[arm][label] = result
            save(output / arm / (label + '.json'), result)
            families = result['per_camera_family']
            report['arms'][arm][label] = dict(metrics=result['metrics_on_evaluable_regions'],
                source_macro_f1=sum(r['f1'] for r in families if r['f1'] is not None) /
                    sum(r['f1'] is not None for r in families),
                camera_families=families, source_groups=source_metrics(scorer, timeline, result),
                unknown_excluded_predictions=result['unknown_excluded_predictions'],
                partial_positive_excluded_predictions=result['partial_positive_excluded_predictions'])
    reference = full['DENSE_UNION']['strict']
    reference_hits = {r['event_id'] for r in reference['matching']['pairs']}
    for arm in names:
        hits = {r['event_id'] for r in full[arm]['strict']['matching']['pairs']}
        report['arms'][arm]['strict_vs_current'] = dict(
            recovered_event_count=len(hits - reference_hits), lost_event_count=len(reference_hits - hits))
    report['coverage'] = reference['coverage']
    report['limitations'] = [
        'Source completion declarations, with existing uncertain regions excluded; not expert-guaranteed complete annotation.',
        '33 videos have historical exposure; choosing among seven incorporates selection influence.',
        'STATIC_FINAL has historical training/selection overlap; capability reference, not an unseen-data model.',
        'Strict time-only F1; original annotations do not support exact competition XY scoring.',
        'CPU decoding with GPU models is a diagnostic timing condition, not official GPU competition speed points.',
        'No retraining or rule changes from this evaluation.']
    save(output / 'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=EXP / 'runs/packet_v001/bundle')
    parser.add_argument('--run', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not args.check and args.run is None:
        parser.error('--run is required for actual scoring')
    args.output.mkdir(parents=True, exist_ok=False)
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), command=[sys.executable, *sys.argv],
                 completed=False, exit_code=1, scoring_runs=0, training_runs=0, network_calls=0)
    save(args.output / 'run_status.json', state)
    try:
        if args.check:
            _, candidates, manifest, _, _ = prepare(args.bundle)
            save(args.output / 'check.json', dict(passed=True, arms=[a['name'] for a in candidates['arms']],
                                                videos=len(manifest['video_ids']), scoring_runs=0))
        else:
            result = summarize(args.bundle, args.run, args.output, state)
            print(json.dumps({k: v['strict']['metrics'] for k, v in result['arms'].items()}))
        state.update(completed=True, exit_code=0)
    except BaseException:
        state['error'] = traceback.format_exc()
        raise
    finally:
        state['ended_utc'] = datetime.now(timezone.utc).isoformat()
        save(args.output / 'run_status.json', state)


if __name__ == '__main__':
    main()
