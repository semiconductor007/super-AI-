"""Score a sealed same-batch154 dense ensemble pair with unchanged evaluators."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys

sys.dont_write_bytecode = True
EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
FINAL = ROOT / 'experiments/20261109_final154_refit'
BASE_BUNDLE = FINAL / 'runs/evaluation_packet_v002/bundle'
OLD_RUN = (FINAL / 'runs/server_full_runtime_v001/collection_20261110T044628508436Z'
           / 'extracted/runs/final154_v001')
OLD_RECEIPT_SHA = 'faf894f493ebf2c1eef2657ecd1a206fc407ad4253fca7dd86047494b56d8ca5'
OLD_SUMMARY = FINAL / 'runs/scores_v001/summary.json'
OLD_SUMMARY_SHA = 'f0ffe39e25621c00a725ea05fdb962bef7c393be07c7a28f5ab2f0f2b338295d'
FINAL_PLAN_SHA = 'd3d6cecfa887d46bfed92e9ff47b80984895244928375d4c85d698b52bd2a476'
ENTRIES = dict(BASE154='participant.table_guard_v001.channel_solution:Solution',
               ENSEMBLE154='participant.dense_ensemble_v001.solution:Solution')
SCOPES = ('external130', 'public15')
NORMALIZATION = dict(dense='ee3e9ba002b8a36add4f4e8988f1fda2d00b2e36a88d6e5b878a5b31bc8c0fa8',
                     window='418059c84f9d534fa707656e033ce220be52d1242895e814009cb7903a1b2b6e')


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


final = load_module('frozen_final154_pair_scoring', FINAL / 'code/score_final154.py')
external, public, require = final.external, final.public, final.require


def equivalent(left, right):
    """Exact structure/counts, allowing only floating summation roundoff."""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(equivalent(left[k],right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(equivalent(a,b) for a,b in zip(left,right))
    if type(left) is float and type(right) is float:
        return math.isclose(left,right,rel_tol=0,abs_tol=1e-12)
    return type(left) is type(right) and left == right


def original_assets(io):
    path = BASE_BUNDLE / 'final_plan.json'
    require(io.sha(path) == FINAL_PLAN_SHA, 'Accepted final154 asset plan changed')
    plan = io.read_json(path)
    require(plan['chain'] == 'CHANNEL_TABLE' and set(plan['weight_sha256']) ==
            {'dense', 'window', 'gap', 'table', 'table_metadata'}, 'Unexpected final154 graph')
    metadata_path = BASE_BUNDLE / 'overlay/pingpang/participant/weights/table_guard_v001/metadata.json'
    require(io.sha(metadata_path) == plan['weight_sha256']['table_metadata'], 'Frozen table metadata changed')
    metadata = io.read_json(metadata_path)
    require(metadata['weights_sha256'] == plan['weight_sha256']['table'], 'Table metadata weight differs')
    source_plan = io.read_json(BASE_BUNDLE / 'external_plan.json')
    base = next(a for a in source_plan['arms'] if a['name'] == 'CHANNEL_TABLE')
    relative = 'pingpang/participant/channel_adaptation_v001/solution.py'
    source, = [r for r in base['files'] if r['path'] == relative]
    local = ROOT / base['local_runtime'] / relative
    require(io.sha(local) == source['sha256'], 'Frozen channel loading source changed')
    require("GapRuntime(weights/'masked_gap_v001/model.json')" in local.read_text(encoding='utf-8'),
            'Frozen gap loading path differs')
    return plan['weight_sha256'], metadata, dict(
        path='pingpang/participant/weights/masked_gap_v001/model.json',
        source_path=relative, source_sha256=source['sha256'],
        evidence='Explicit frozen GapRuntime path plus matching runtime file SHA before/after each arm',
        independent_loaded_status_hash_available=False)


def check_loaded_weights(status, expected, metadata, gap_basis, *, ensemble):
    final.check_weights(status, expected)
    info = status['solution_info']
    heads = info['channel_adaptation']['head_assets']
    for name, digest in NORMALIZATION.items():
        require(heads[f'channel_adaptation_v001/{name}/normalization.json'] == digest,
                'Loaded normalization changed: ' + name)
    require(info['table_guard']['model']['metadata'] == metadata,
            'Loaded table metadata differs from the accepted154 metadata')
    extra = info.get('dense_probability_ensemble')
    if ensemble:
        require(extra is not None and extra.get('version') == 'v001'
                and extra.get('base') == 'CHANNEL_TABLE_FINAL154_V001'
                and extra.get('additional_dense_sha256') == expected['balanced_dense']
                and extra.get('normalization_sha256') == NORMALIZATION['dense']
                and extra.get('weights') == [0.5, 0.5]
                and extra.get('combination') == 'arithmetic probability mean before unchanged selection'
                and extra.get('additional_visual_forwards') == 0
                and extra.get('shared_candidate_features') is True
                and extra.get('window_gap_table_unchanged') is True,
                'Actual loaded dense ensemble metadata differs from the fixed candidate')
    else:
        require(extra is None, 'Baseline enabled the extra ensemble head')
    return dict(dense=dict(sha256=expected['dense'], evidence='loaded solution_info head_assets'),
        window=dict(sha256=expected['window'], evidence='loaded solution_info head_assets'),
        table=dict(sha256=expected['table'], evidence='loaded solution_info table_guard model and metadata'),
        gap=dict(gap_basis, sha256=expected['gap']), normalization=NORMALIZATION,
        extra_dense=extra, baseline_extra_dense_not_enabled=not ensemble)


def check_run(io, folder, record, entry, scope):
    require(record.get('exit_code') == 0 and not record.get('stop_reason'),
            'Failed or interrupted scope receipt')
    manifest = external.MEDIA_SHA if scope == 'external130' else public.MANIFEST_SHA
    status, hashes = final.check_run(io, folder, record, entry, manifest)
    command = io.read_json(folder / 'execution.json')['command']
    require(command[command.index('--solution') + 1] == entry,
            'Executed --solution differs from sealed scope entrypoint')
    fps = status['performance']['infer_fps']
    require(type(fps) in (int, float) and math.isfinite(fps) and fps > 0,
            'Invalid official inference FPS')
    return status, hashes


def score_public(io, folder, status):
    """The final154 public adapter, retaining the frozen evaluator's angle rows."""
    public.require_hash(final.MANIFEST, public.MANIFEST_SHA, 'Public15 manifest')
    public.require_hash(final.GROUND_TRUTH, public.GT_SHA, 'Public15 labels')
    scorer = public.import_scorer()
    videos = public.check_manifest(io.read_json(final.MANIFEST))
    predictions = folder / 'predictions.jsonl'
    public.check_status(status, videos, scorer.load_events(predictions, videos))
    result = scorer.evaluate(final.MANIFEST, final.GROUND_TRUTH, predictions, folder / 'run_status.json')
    return dict(scores=result['scores'], events=result['aggregate_event_metrics'],
        per_angle=result['per_angle'], infer_fps=status['performance']['infer_fps'], timing=status['timing'])


def score_external(io, package, wrapper, engine, folder, status):
    predictions = io.read_predictions(folder / 'predictions.jsonl')
    completion = io.check_complete_run(status, predictions, package['manifest'], 0)
    engine.validate_data(package['manifest'], package['annotations'], predictions)
    details, breakdowns = io.evaluate_frozen(package, wrapper, predictions)
    return details, breakdowns, completion


def source_comparison(candidate, baseline):
    result = {}
    for metric in external.METRICS:
        old = {r['source_group']:r for r in baseline[metric]['per_source_group']}
        new = {r['source_group']:r for r in candidate[metric]['per_source_group']}
        require(old.keys() == new.keys(), 'External source-group coverage differs')
        rows = []
        for group in old:
            require(old[group]['scored_events'] == new[group]['scored_events'],
                    'External source-group denominator changed')
            rows.append(dict(source_group=group, baseline=old[group], candidate=new[group],
                delta={k:new[group][k]-old[group][k] if new[group][k] is not None and old[group][k] is not None else None
                       for k in ('TP', 'FP', 'FN', 'precision', 'recall', 'F1')}))
        result[metric] = rows
    return result


def fixed32_pair(io, package, base_details, candidate_details):
    # fixed_external32().baseline is the OLD121 arm. Its .final is the supplied
    # run. Do not accidentally compare either new154 arm with that old baseline.
    base = final.fixed_external32(io, package, base_details['safe'])
    candidate = final.fixed_external32(io, package, candidate_details['safe'])
    require(base['baseline'] == candidate['baseline'], 'Historical external32 control differs')
    return dict(role='Auxiliary fixed32 comparison; does not change the adoption gate',
        exposure='Previously evaluated fixed source subset, not a fresh blind test',
        baseline_name='same-batch BASE154', candidate_name='same-batch ENSEMBLE154',
        videos=32, source_groups=12, split_sha256=final.EXTERNAL32_SPLIT_SHA,
        historical121_reference=dict(identity='Earlier CHANNEL_TABLE121 arm A; not the adoption baseline',
                                     metrics=base['baseline']),
        baseline=base['final'], candidate=candidate['final'],
        comparison=external.compare(candidate['final'], base['final']))


def locate_bundle(io, receipt, supplied):
    if supplied is not None:
        bundle = supplied.resolve()
    else:
        matches = [p.parent for p in (EXP / 'runs').glob('*/bundle/ensemble_plan.json')
                   if io.sha(p) == receipt['plan_sha256']]
        require(len(matches) == 1, 'Pass --bundle-root for the unique sealed local evaluation bundle')
        bundle = matches[0]
    require(io.sha(bundle / 'ensemble_plan.json') == receipt['plan_sha256'],
            'Batch does not refer to the supplied sealed comparison plan')
    manifest = io.read_json(bundle / 'PAYLOAD_MANIFEST.json')
    require(manifest['labels_included'] is False, 'Unexpected evaluation packet label inclusion')
    names = []
    for row in manifest['files']:
        path = (bundle / row['path']).resolve()
        require(path.is_relative_to(bundle), 'Payload path escapes its bundle')
        require(path.is_file() and path.stat().st_size == row['bytes'] and io.sha(path) == row['sha256'],
                'Sealed comparison payload changed: ' + row['path'])
        names.append(row['path'])
    require(len(names) == len(set(names)), 'Duplicate payload manifest members')
    for name in ('external_plan.json', 'public_plan.json'):
        require(io.sha(bundle / name) == io.sha(BASE_BUNDLE / name), 'Fixed engine/media source plan changed')
    for local, packed in (('protocol_v001.json', 'ensemble_protocol.json'),
                          ('speed_budget_v001.json', 'speed_budget.json')):
        require(io.sha(bundle / packed) == io.sha(EXP / local), 'Comparison protocol or speed target changed')
    policy = io.read_json(bundle / 'ensemble_plan.json')
    require(policy['entries'] == ENTRIES and policy['weights'] == [0.5, 0.5]
            and policy['target_inference_fps'] == 55 and policy['scopes'] == list(SCOPES)
            and policy['order'] == list(ENTRIES) and policy['additional_visual_forwards'] == 0,
            'Unexpected fixed pair policy')
    weights = io.read_json(bundle / 'final_plan.json')['weight_sha256']
    original, metadata, gap_basis = original_assets(io)
    require(set(weights) == {*original, 'balanced_dense'}
            and all(weights[k] == v for k,v in original.items())
            and weights['balanced_dense'] == policy['balanced_dense_sha256'], 'Ensemble graph assets differ')
    fit_candidates = list((EXP / 'runs').glob('dense154_fit*/fit/fit_result.json'))
    fits = [p for p in fit_candidates if io.sha(p) == policy['training_fit_receipt_sha256']]
    require(len(fits) == 1, 'Missing unique sealed extra-dense154 training receipt')
    fit = io.read_json(fits[0])
    require(fit['training_videos'] == 154 and fit['epochs'] == 80 and fit['optimizer_steps'] == 1760
            and fit['model_sha256'] == weights['balanced_dense'], 'Extra dense fit identity differs')
    return bundle, weights, metadata, gap_basis


def paired_score(io, run, bundle_root):
    receipt_path = run / 'batch_receipt.json'
    receipt = io.read_json(receipt_path)
    require(receipt.get('completed') is True and receipt.get('exit_code') == 0
            and receipt['engine_sha256'] == external.ENGINE_SHA
            and set(receipt['arms']) == set(ENTRIES)
            and (run / 'batch.exit_code.txt').read_text(encoding='utf-8-sig').strip() == '0',
            'Incomplete or wrong same-batch154 comparison')
    receipt_sha = io.sha(receipt_path)
    bundle, weights, metadata, gap_basis = locate_bundle(io, receipt, bundle_root)
    require(io.sha(external.EXTERNAL / 'analysis/labels_v006_receipt.json') == external.LABEL_RECEIPT_SHA,
            'External130 label receipt changed')
    package, wrapper, engine, _ = io.verified_package()
    evidence, scored, details, statuses = {}, {}, {}, {}
    for arm, entry in ENTRIES.items():
        record = receipt['arms'][arm]
        require(record['entrypoint'] == entry and record['weights_before'] == weights
                and record['weights_after'] == weights and set(record['scopes']) == set(SCOPES),
                'Incomplete weights or scope coverage for ' + arm)
        evidence[arm], scored[arm], statuses[arm] = {}, {}, {}
        for scope in SCOPES:
            folder = run / arm / scope
            status, files = check_run(io, folder, record['scopes'][scope], entry, scope)
            loaded = check_loaded_weights(status, weights, metadata, gap_basis, ensemble=arm == 'ENSEMBLE154')
            statuses[arm][scope] = status
            evidence[arm][scope] = dict(files_sha256=files, loaded_weight_evidence=loaded,
                engine_sha256=external.ENGINE_SHA, input_manifest_sha256=record['scopes'][scope]['input_manifest_sha256'])
            if scope == 'external130':
                details[arm], breakdowns, completion = score_external(io, package, wrapper, engine, folder, status)
                scored[arm][scope] = dict(breakdowns=breakdowns, completion=completion)
            else:
                scored[arm][scope] = score_public(io, folder, status)
            require(files == {name:io.sha(folder/name) for name in external.RUN_FILES},
                    'Inputs changed during scoring: ' + arm + '/' + scope)
    base_ext = scored['BASE154']['external130']['breakdowns']
    candidate_ext = scored['ENSEMBLE154']['external130']['breakdowns']
    comparison = external.compare(candidate_ext['safe']['all130_diagnostic'], base_ext['safe']['all130_diagnostic'])
    base_pub, candidate_pub = (scored[a]['public15'] for a in ENTRIES)
    total_delta = candidate_pub['scores']['total_out_of_100'] - base_pub['scores']['total_out_of_100']
    pub_by_angle = {r['angle']:r for r in base_pub['per_angle']}
    angle_deltas = [dict(angle=r['angle'], delta={k:r[k]-pub_by_angle[r['angle']][k]
                    for k in ('tp', 'fp', 'fn', 'f1', 'accuracy_points')}) for r in candidate_pub['per_angle']]
    fps = {a:{s:statuses[a][s]['performance']['infer_fps'] for s in SCOPES} for a in ENTRIES}
    gate = dict(external_safe_spatiotemporal_improves=comparison['representative_spatiotemporal']['delta']['F1'] > 0,
        public_angle_weighted_total_improves=total_delta > 0,
        candidate_external_inference_fps_at_least_55=fps['ENSEMBLE154']['external130'] >= 55,
        candidate_public_inference_fps_at_least_55=fps['ENSEMBLE154']['public15'] >= 55)
    require(io.sha(receipt_path) == receipt_sha, 'Batch receipt changed while scoring')
    return dict(schema='same_batch154_probability_ensemble_comparison.v1', baseline='BASE154', candidate='ENSEMBLE154',
        baseline_self_check=False, same_batch=True, batch_receipt_sha256=receipt_sha,
        ensemble_plan_sha256=receipt['plan_sha256'], speed_budget_sha256=io.sha(EXP/'speed_budget_v001.json'),
        weights_sha256=weights, inference_evidence=evidence,
        external130=dict(not_official_score=True, safe_all130=comparison,
            per_source_group=source_comparison(candidate_ext['safe']['all130_diagnostic'],base_ext['safe']['all130_diagnostic']),
            baseline_completion=scored['BASE154']['external130']['completion'],
            candidate_completion=scored['ENSEMBLE154']['external130']['completion'],
            baseline_breakdowns=external.summarize(base_ext), candidate_breakdowns=external.summarize(candidate_ext)),
        external32=fixed32_pair(io, package, details['BASE154'], details['ENSEMBLE154']),
        public15=dict(baseline=base_pub, candidate=candidate_pub, total_delta=total_delta, per_angle_delta=angle_deltas),
        speed=dict(target_inference_fps=55, official_inference_fps=fps,
                   scope='Official complete inference timer, not preparation or cached-head replay speed'),
        adoption_conditions=gate, adoption_gate_pass=all(gate.values()),
        data_boundaries=dict(former33='training-in; not evaluated here', independent_blind_test=False,
            external130='Mixed reference labels with prior model-selection exposure; not official hidden scores'),
        training_data_scored=False, protected33_used_for_scoring=False,
        scoring_source_sha256={str(p.relative_to(ROOT)).replace('\\','/'):io.sha(p) for p in
                              (Path(__file__), FINAL/'code/score_final154.py', external.ORIGINAL_SCORER, public.SCORER_PATH)})


def check_baseline(io):
    """Only the already-sealed old154 run is evaluated; no new candidate read."""
    require(io.sha(OLD_RUN/'batch_receipt.json') == OLD_RECEIPT_SHA
            and io.sha(OLD_SUMMARY) == OLD_SUMMARY_SHA, 'Frozen154 baseline evidence changed')
    receipt, historical = io.read_json(OLD_RUN/'batch_receipt.json'), io.read_json(OLD_SUMMARY)
    weights, metadata, gap_basis = original_assets(io)
    require(receipt['completed'] is True and receipt['exit_code'] == 0
            and receipt['weight_sha256'] == receipt['runtime_weights_before'] == receipt['runtime_weights_after'] == weights,
            'Frozen154 baseline weight evidence differs')
    package, wrapper, engine, _ = io.verified_package()
    statuses, hashes, loaded = {}, {}, {}
    for scope in SCOPES:
        statuses[scope], hashes[scope] = check_run(io, OLD_RUN/scope, receipt['scopes'][scope], ENTRIES['BASE154'], scope)
        loaded[scope] = check_loaded_weights(statuses[scope], weights, metadata, gap_basis, ensemble=False)
    pub = score_public(io, OLD_RUN/'public15', statuses['public15'])
    require(all(equivalent(pub[key], historical['public15']['final'][key]) for key in historical['public15']['final']),
            'Frozen154 public score did not reproduce')
    detail, ext, completion = score_external(io, package, wrapper, engine, OLD_RUN/'external130', statuses['external130'])
    require(equivalent(external.summarize(ext), historical['external130']['final']), 'Frozen154 external metrics did not reproduce')
    aux = final.fixed_external32(io, package, detail['safe'])
    require(equivalent(aux['final'], historical['external32']['final']), 'Frozen154 fixed32 auxiliary did not reproduce')
    st = ext['safe']['all130_diagnostic']['representative_spatiotemporal']['micro']['F1']
    require(math.isclose(pub['scores']['total_out_of_100'], 87.676767676767675, rel_tol=0, abs_tol=1e-12)
            and math.isclose(st, 0.7853211009174312, rel_tol=0, abs_tol=1e-12),
            'Unexpected frozen154 anchor values')
    return dict(schema='same_batch154_scoring_baseline_selfcheck.v1', baseline_self_check=True,
        checked_utc=datetime.now(timezone.utc).isoformat(), candidate_outputs_read=False,
        original_receipt_sha256=OLD_RECEIPT_SHA, original_summary_sha256=OLD_SUMMARY_SHA,
        equality_check='Exact structure and integer counts; float arithmetic absolute tolerance 1e-12 only',
        public_total=pub['scores']['total_out_of_100'], public_per_angle=pub['per_angle'],
        external_safe_time_f1=ext['safe']['all130_diagnostic']['representative_time']['micro']['F1'],
        external_safe_spatiotemporal_f1=st, external32_final154=aux['final'],
        complete=completion['complete'], run_files_sha256=hashes, loaded_weight_evidence=loaded,
        adoption_evaluated=False, new_training_runs=0, new_video_inference_runs=0,
        protected33_used_for_scoring=False, score_pair_sha256=io.sha(Path(__file__)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', type=Path)
    parser.add_argument('--bundle-root', type=Path)
    parser.add_argument('--check-baseline', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.check_baseline == bool(args.run_root) or (args.check_baseline and args.bundle_root):
        parser.error('Use either --check-baseline or --run-root (with optional --bundle-root)')
    output = args.output.resolve()
    require(output.is_relative_to(EXP) and not output.exists(), 'Use a new output directory within this experiment')
    io = external.load_scorer()
    report = check_baseline(io) if args.check_baseline else paired_score(io,args.run_root.resolve(),args.bundle_root)
    output.mkdir(parents=True, exist_ok=False)
    io.write_new(output/'summary.json', report)
    if args.check_baseline:
        print(json.dumps({key:report[key] for key in ('baseline_self_check','public_total','external_safe_spatiotemporal_f1')},ensure_ascii=False))
    else:
        print(json.dumps(dict(adoption_gate_pass=report['adoption_gate_pass'], conditions=report['adoption_conditions'],
            public_delta=report['public15']['total_delta'], external_delta=report['external130']['safe_all130'],
            speed=report['speed']),ensure_ascii=False))


if __name__ == '__main__':
    main()
