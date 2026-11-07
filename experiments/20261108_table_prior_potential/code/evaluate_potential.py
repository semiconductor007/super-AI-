"""One frozen CPU-cache comparison of the unchanged E06 spatial prior.

No image inference, fitting, parameter search, protected33 or public15 access.
All four predictions are sealed before timeline loading and four strict scores.
"""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
ADAPT = ROOT / 'experiments/20261108_channel_event_adaptation'
HELPERS = ADAPT / 'code/evaluate_adapted.py'
PRIOR = ROOT / 'experiments/20261021_static_revisit/versions/v001/participant/pingpang/participant/e06_v001/prior.py'
WHITELIST = ROOT / 'experiments/20261102_research_foundation/data/development_videos.json'


def module_from_path(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


helper = module_from_path('table_potential_helpers', HELPERS)
read, lines, save, sha = helper.read, helper.lines, helper.save, helper.sha
load_dataset, prepare_inputs = helper.load_dataset, helper.prepare_inputs
identity, compact, difference = helper.identity, helper.compact, helper.difference
BASE, NEW, GAP, RESERVOIR, SCORER = helper.BASE, helper.NEW, helper.GAP, helper.RESERVOIR, helper.SCORER
prior_api = module_from_path('table_potential_fixed_prior', PRIOR)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def path_key(path):
    return Path(path).resolve().relative_to(ROOT).as_posix()


def candidate_points(candidates):
    return [dict(candidate_id=c['candidate_id'], frame_id=c['native_frame'],
                 pts_seconds=c['native_pts_seconds'], x=c['center_observation']['x'],
                 y=c['center_observation']['y']) for c in candidates]


def spatial_mask(points, prior, config):
    _, receipt = prior_api.select(points, prior, config)
    return np.asarray([d['kept'] for d in receipt['decisions']], dtype=bool), receipt


def make_prior(evidence, video, config):
    pts = video['pts_seconds']
    require(evidence['pts_seconds'] == pts, 'Table/native PTS differ: ' + video['clip_id'])
    require(all(evidence[k] == video[k] for k in ('width', 'height', 'frame_count')),
            'Table/native metadata differ: ' + video['clip_id'])
    intervals = [b-a for a, b in zip(pts, pts[1:]) if b > a]
    duration = pts[-1]-pts[0]+median(intervals) if len(pts) >= 2 and intervals else 0.
    require(abs(evidence['duration_seconds']-duration) < 1e-10, 'Duration adapter mismatch')
    samples = evidence['samples']
    require([s['target_relative_seconds'] for s in samples] == [0., .48, .96], 'Sample targets changed')
    for sample in samples:
        target = sample['target_relative_seconds']
        errors = [abs(p-pts[0]-target) for p in pts]
        minimum = min(errors)
        expected = next(f for f, error in enumerate(errors) if error <= minimum + 1e-12)
        require(sample['frame_id'] == expected and sample['pts_seconds'] == pts[expected],
                'Table sample is not nearest native PTS')
    all_valid = len(samples) == 3 and all(s['status'] == 'single_valid' and
        len(s['boxes']) == len(s['valid_boxes']) == 1 for s in samples)
    # A GT score of one only clears the confidence gate; IoU is still measured.
    observations = [dict(box=s['valid_boxes'][0] if all_valid else [], score=1. if all_valid else 0.,
                         frame_id=s['frame_id'], pts_seconds=s['pts_seconds']) for s in samples]
    fps_adapter = len(pts)/duration if duration > 0. else 0.
    prior = prior_api.build_prior(observations, evidence['width'], evidence['height'],
                                  fps_adapter, len(pts), config)
    return prior, dict(duration_seconds=duration, fps_for_old_api_only=fps_adapter,
                       sample_statuses=[s['status'] for s in samples], all_three_single_valid=all_valid)


def readmit_gap(base_events, receipt, prior, config):
    """Use the frozen proposal/classification receipt; change spatial admission only."""
    by_id = {d['candidate_id']: d for d in receipt['decisions']}
    candidates = receipt['proposals']
    require(len(by_id) == len(candidates), 'Gap proposal/decision count mismatch')
    current, accepted, rejected = list(base_events), [], []
    spatial = []
    for candidate in sorted(candidates, key=lambda c: (-by_id[c['candidate_id']]['margin'],
                                                       c['pts_seconds'], c['frame_id'])):
        decision = by_id[candidate['candidate_id']]
        if decision['predicted_class'] != 0:
            rejected.append(dict(candidate_id=candidate['candidate_id'], reason='classified_non_table',
                                 predicted_class=decision['predicted_class']))
            continue
        keep, detail = spatial_mask([candidate], prior, config)
        spatial.extend(detail['decisions'])
        if not keep[0]:
            rejected.append(dict(candidate_id=candidate['candidate_id'], reason='strong_outside_evidence'))
            continue
        conflicts = [event['candidate_id'] for event in current if
                     abs(event['pts_seconds']-candidate['pts_seconds']) < receipt['minimum_interval_seconds']]
        if conflicts:
            rejected.append(dict(candidate_id=candidate['candidate_id'], reason='minimum_interval_conflict',
                                 conflicts=conflicts))
        else:
            current.append(dict(candidate, selected_model='masked_gap_v001',
                                probabilities=decision['probabilities'], margin=decision['margin']))
            accepted.append(candidate['candidate_id'])
    current.sort(key=lambda event: (event['pts_seconds'], event['frame_id']))
    old_ids, new_ids = set(receipt['accepted_ids']), set(accepted)
    return current, dict(accepted_ids=accepted, rejected=rejected, spatial_decisions=spatial,
        proposal_count=len(candidates), table_class_count=len(spatial),
        spatially_rejected=sum(not d['kept'] for d in spatial),
        baseline_accepted_ids=receipt['accepted_ids'], newly_admitted_ids=sorted(new_ids-old_ids),
        no_longer_admitted_ids=sorted(old_ids-new_ids),
        rejection_counts=dict(Counter(r['reason'] for r in rejected)),
        minimum_interval_seconds=receipt['minimum_interval_seconds'])


def select_prepared(prediction, prepared, gap_receipt, prior, config, separation):
    from participant.event_decision_v001.selection import select_events
    from participant.event_window_v001.selection import select_window_events
    from participant.event_union_v001.runtime import combine_events

    inputs, parent_rows, windows = prepared
    pool = prediction['candidates']
    require(pool == inputs[0], 'Prepared candidate pool changed')
    keep, spatial = spatial_mask(candidate_points(pool), prior, config)
    probabilities = prediction['probabilities']
    dense_events = select_events([c for c, k in zip(pool, keep) if k], probabilities[keep],
                                 minimum_separation_seconds=separation)
    parent_pool = [pool[i] for i in parent_rows]
    parent_keep = keep[parent_rows]
    presence, location = prediction['presence'], prediction['location_logits']
    restricted, selected_presence, window_changes = [], [], []
    counts = Counter(total_windows=len(windows))
    for index, window in enumerate(windows):
        members = window['member_rows']
        require(bool(members), 'Original window unexpectedly empty')
        eligible = float(presence[index][0]) > max(float(v) for v in presence[index][1:])
        retained = [i for i in members if parent_keep[i]]
        winner = min(members, key=lambda i: (-float(location[i][0]), parent_pool[i]['native_frame']))
        replacement = (min(retained, key=lambda i: (-float(location[i][0]), parent_pool[i]['native_frame']))
                       if retained else None)
        masked = not parent_keep[winner]
        relocated = replacement is not None and replacement != winner
        empty = not retained
        for prefix in ('all', 'table_presence') if eligible else ('all',):
            counts[prefix + '_windows'] += 1
            counts[prefix + '_original_winner_masked'] += int(masked)
            counts[prefix + '_relocated'] += int(relocated)
            counts[prefix + '_empty'] += int(empty)
        if masked or empty:
            window_changes.append(dict(window_id=window['window_id'], original_frame=parent_pool[winner]['native_frame'],
                selected_frame=None if replacement is None else parent_pool[replacement]['native_frame'],
                original_winner_masked=bool(masked), relocated=relocated, empty=empty,
                table_presence_eligible=eligible, original_members=len(members), retained_members=len(retained)))
        if retained:
            # Context, row indices, window_index, presence and all location logits stay fixed.
            restricted.append(dict(window, member_rows=retained))
            selected_presence.append(presence[index])
    window_events = select_window_events(parent_pool, restricted, selected_presence, location,
                                         minimum_separation_seconds=separation)
    base_events = combine_events(dense_events, window_events, minimum_separation_seconds=separation)
    final_events, gap_detail = readmit_gap(base_events, gap_receipt, prior, config)
    table_eligible = np.asarray([p[0] > max(p[1:]) for p in probabilities], dtype=bool)
    return final_events, dict(dense_candidates=len(pool), spatially_rejected_candidates=int((~keep).sum()),
        table_class_dense_candidates=int(table_eligible.sum()),
        spatially_rejected_table_class_candidates=int((table_eligible & ~keep).sum()),
        candidate_spatial_decisions=[d for d in spatial['decisions'] if not d['kept']],
        window_counts=dict(counts), window_changes=window_changes,
        dense_events=len(dense_events), window_events=len(window_events), union_events=len(base_events),
        final_events=len(final_events), gap=gap_detail)


def event_change(before, after):
    old = {row: event for row, event in zip(identity(before), before)}
    new = {row: event for row, event in zip(identity(after), after)}
    return dict(removed=[old[k] for k in sorted(old.keys()-new.keys())],
                added=[new[k] for k in sorted(new.keys()-old.keys())],
                same_identity_changed_fields=[dict(before=old[k], after=new[k])
                    for k in sorted(old.keys() & new.keys()) if old[k] != new[k]])


def current_frame_diagnostic(evidence, points, prior, config):
    """Descriptive only: current raw GT box is never used as another selection arm."""
    frames = {f['frame_id']: f for f in evidence['frame_boxes']}
    keep, _ = spatial_mask(points, prior, config)
    counts = Counter(total=len(points))
    for point, kept in zip(points, keep):
        row = frames[point['frame_id']]
        require(row['pts_seconds'] == point['pts_seconds'], 'Point/current-frame PTS mismatch')
        single = row['status'] == 'single_valid' and len(row['boxes']) == len(row['valid_boxes']) == 1
        counts['current_frame_single_valid' if single else 'current_frame_unusable'] += 1
        counts['fixed_prior_rejected'] += int(not kept)
        if single:
            b = row['valid_boxes'][0]
            inside = b[0] <= point['x'] <= b[2] and b[1] <= point['y'] <= b[3]
            counts['inside_current_raw_rectangle' if inside else 'outside_current_raw_rectangle'] += 1
            if not kept:
                counts['fixed_rejected_inside_current_raw_rectangle' if inside else
                       'fixed_rejected_outside_current_raw_rectangle'] += 1
        elif not kept:
            counts['fixed_rejected_without_current_single_box'] += 1
    return dict(counts)


def table_variability(evidence, prior):
    boxes = [f['valid_boxes'][0] for f in evidence['frame_boxes']
             if f['status'] == 'single_valid' and len(f['boxes']) == len(f['valid_boxes']) == 1]
    result = dict(total_frames=evidence['frame_count'], single_valid_frames=len(boxes),
        distinct_valid_boxes=len({tuple(b) for b in boxes}),
        max_coordinate_range_px=max((max(b[k] for b in boxes)-min(b[k] for b in boxes)
                                    for k in range(4)), default=None),
        full_table_completeness='unknown; rectangles do not certify whole table visibility')
    if prior['usable']:
        result['min_current_frame_iou_with_fixed_raw_box'] = min(
            (prior_api.iou(b, prior['raw_box']) for b in boxes), default=None)
    return result


def fp_changes(before, after):
    def indexed(result):
        return {(p['clip_id'], p['candidate_id'], p['frame_id'], p['pts_seconds'], p['x'], p['y']): p
                for p in result['event_outcomes'] if p['assessment'] == 'fp_in_evaluable_range'}
    old, new = indexed(before), indexed(after)
    return dict(removed_fp=[old[k] for k in sorted(old.keys()-new.keys())],
                new_fp=[new[k] for k in sorted(new.keys()-old.keys())],
                removed_fp_count=len(old.keys()-new.keys()), new_fp_count=len(new.keys()-old.keys()))


def source_changes(before, after):
    previous = {r['camera_family']: r for r in before['per_camera_family']}
    return [dict(camera_family=r['camera_family'], before={k: previous[r['camera_family']][k]
                for k in ('tp', 'fp', 'fn', 'f1')}, after={k: r[k] for k in ('tp', 'fp', 'fn', 'f1')},
                delta={k: r[k]-previous[r['camera_family']][k] for k in ('tp', 'fp', 'fn', 'f1')})
            for r in after['per_camera_family']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=EXP/'runs/evaluation_v001')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=1, phase='preparing', scoring_runs=0,
                  protected33_used=False, public15_used=False, training_fits=0, image_model_forwards=0)
    save(args.output/'run_status.json', status)

    def log(data):
        message = json.dumps(data, ensure_ascii=False, allow_nan=False)
        print(message, flush=True)
        with (args.output/'console.log').open('a', encoding='utf-8') as stream:
            stream.write(message+'\n')

    try:
        sys.path.insert(0, str(BASE))
        import torch
        torch.set_num_threads(1)
        import participant
        participant.__path__.append(str(NEW))
        from participant.channel_adaptation_v001.runtime import Runtime
        from participant.masked_gap_v001.runtime import Runtime as GapRuntime

        dataset = ADAPT/'runs/dataset_v002'
        evidence_path = EXP/'runs/table_evidence_v001/table_evidence.json'
        split_path = RESERVOIR/'splits/lofo_by_video.json'
        baseline_paths = dict(MASKED=GAP, CHANNEL=ADAPT/'runs/evaluation_v001/paired_enriched')
        dense, window = load_dataset(dataset/'dense'), load_dataset(dataset/'window')
        allowed = set(read(WHITELIST)['video_ids'])
        videos = {v['clip_id']: v for v in read(RESERVOIR/'runtime/videos.json')['clips']}
        evidence_rows = read(evidence_path)['videos']
        evidence = {v['video_id']: v for v in evidence_rows}
        require(len(allowed) == len(videos) == len(evidence_rows) == 121 and
                set(videos) == set(evidence) == allowed, 'Expected exactly the development121 whitelist')
        expected_groups = {(vid, view) for vid in allowed for view in ('original', 'augmented')}
        for data in (dense, window):
            # Empty videos have no indexed rows; the inherited defaultdicts
            # provide empty inputs and the full121 baseline check covers them.
            require(set(data['groups']) <= expected_groups and set(data['windows']) <= expected_groups,
                    'Feature group outside development121 or known views')
        folds = read(split_path)['folds']
        held = [vid for fold in folds for vid in fold['held_out_video_ids']]
        require(len(folds) == 10 and len(held) == 121 and set(held) == allowed, 'Invalid source fold coverage')
        for fold in folds:
            require(set(fold['train_video_ids']) == allowed-set(fold['held_out_video_ids']),
                    'Source split training membership changed')
            for vid in fold['held_out_video_ids']:
                require(all(row['camera_family'] == fold['held_out_family']
                            for row in dense['groups'][(vid, 'original')]), 'Held-out family mismatch')
        observations = defaultdict(list)
        for row in lines(RESERVOIR/'runtime/observations.jsonl'):
            require(row['video_id'] in allowed, 'Observation outside whitelist')
            observations[row['video_id']].append(row)
        require(set(observations) == allowed, 'Missing native observations')
        references = {}
        for chain, path in baseline_paths.items():
            rows = read(path/'predictions_by_video.json')
            references[chain] = {r['video_id']: r['events'] for r in rows}
            require(len(rows) == 121 and set(references[chain]) == allowed, 'Baseline scope differs')
        config = prior_api.Config()
        priors = {vid: make_prior(evidence[vid], videos[vid], config) for vid in sorted(allowed)}
        neutral = dict(usable=False, reason='neutral_equivalence_control', bounds=None, reliability=0.)
        arms = {f'{chain}/{arm}': [] for chain in baseline_paths for arm in ('post_gate', 'pre_gate')}
        baseline_replays = {chain: [] for chain in baseline_paths}
        diagnostics, timing, weights = [], [], {}
        status['phase'] = 'frozen_prediction_replay'
        save(args.output/'run_status.json', status)
        for fold in folds:
            fid = fold['fold_id']
            od = ROOT/f'experiments/20261105_coverage_aware_events/runs/lofo_v001/folds/{fid:02d}'
            ow = ROOT/f'experiments/20261104_event_presence_location/runs/lofo_v001/folds/{fid:02d}'
            nd = ADAPT/f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
            nw = ADAPT/f'runs/lofo_v001/window/folds/{fid:02d}'
            models = dict(MASKED=Runtime(od/'model.pt', od/'normalization.json', ow/'model.pt', ow/'normalization.json'),
                          CHANNEL=Runtime(nd/'model.pt', nd/'normalization.json', nw/'model.pt', nw/'normalization.json'))
            gap_path = GAP/f'weights/fold_{fid:02d}.json'
            gap = GapRuntime(gap_path)
            for base in (od, ow, nd, nw):
                for name in ('model.pt', 'normalization.json'):
                    weights[path_key(base/name)] = sha(base/name)
            weights[path_key(gap_path)] = sha(gap_path)
            for vid in sorted(fold['held_out_video_ids']):
                prior, adapter = priors[vid]
                for chain, view in (('MASKED', 'original'), ('CHANNEL', 'augmented')):
                    tick = time.perf_counter()
                    prepared = prepare_inputs(dense, window, vid, view)
                    prediction = models[chain].predict_prepared(*prepared)
                    gap_result = gap.apply(videos[vid], observations[vid], prediction['events'])
                    baseline = gap_result['events']
                    require(identity(baseline) == identity(references[chain][vid]),
                            f'Frozen baseline candidate/frame/PTS/XY mismatch: {chain}/{vid}')
                    baseline_replays[chain].append(dict(video_id=vid, events=baseline))
                    baseline_seconds = time.perf_counter()-tick
                    tick = time.perf_counter()
                    neutral_events, _ = select_prepared(prediction, prepared, gap_result['receipt'], neutral,
                                                       config, models[chain].minimum_separation_seconds)
                    require(neutral_events == baseline, f'Neutral pre-gate event-field mismatch: {chain}/{vid}')
                    neutral_seconds = time.perf_counter()-tick
                    tick = time.perf_counter()
                    post, post_detail = prior_api.select(baseline, prior, config)
                    post_seconds = time.perf_counter()-tick
                    tick = time.perf_counter()
                    pre, pre_detail = select_prepared(prediction, prepared, gap_result['receipt'], prior,
                                                     config, models[chain].minimum_separation_seconds)
                    pre_seconds = time.perf_counter()-tick
                    if not prior['usable']:
                        require(pre == post == baseline, f'Unusable-prior fallback differs: {chain}/{vid}')
                    for arm, events in (('post_gate', post), ('pre_gate', pre)):
                        arms[f'{chain}/{arm}'].append(dict(video_id=vid, events=events))
                    diagnostic = dict(video_id=vid, chain=chain, source=fold['held_out_family'], fold=fid,
                        prior=prior, duration_adapter=adapter, table_variability=table_variability(evidence[vid], prior),
                        baseline_final_events=len(baseline), post=post_detail, pre=pre_detail,
                        post_event_difference=event_change(baseline, post), pre_event_difference=event_change(baseline, pre),
                        current_frame_diagnostic=dict(
                            candidates=current_frame_diagnostic(evidence[vid], candidate_points(prediction['candidates']), prior, config),
                            baseline_outputs=current_frame_diagnostic(evidence[vid], baseline, prior, config)))
                    diagnostics.append(diagnostic)
                    save(args.output/chain/'receipts'/f'{vid}.json', diagnostic)
                    timing.append(dict(chain=chain, video_id=vid, cached_baseline_seconds=baseline_seconds,
                        model_decision_seconds=prediction['decision_seconds'],
                        gap_seconds=gap_result['receipt']['timing_seconds']['gap_total'],
                        neutral_check_seconds=neutral_seconds, post_gate_seconds=post_seconds, pre_gate_seconds=pre_seconds))
            status['completed_folds'] = fid+1
            save(args.output/'run_status.json', status)
            log(dict(completed_fold=fid, completed_videos=len(arms['MASKED/pre_gate'])))

        for arm, rows in arms.items():
            rows.sort(key=lambda r: r['video_id'])
            save(args.output/arm/'predictions_by_video.json', rows)
            with (args.output/arm/'predictions.jsonl').open('w', encoding='utf-8') as stream:
                for row in rows:
                    for event in row['events']:
                        stream.write(json.dumps(dict(event, video_id=row['video_id']), ensure_ascii=False, allow_nan=False)+'\n')
        for chain, rows in baseline_replays.items():
            rows.sort(key=lambda r: r['video_id'])
            save(args.output/chain/'baseline_replay.json', rows)
        save(args.output/'timing.json', timing)
        input_paths = [WHITELIST, evidence_path, evidence_path.parent/'input_manifest.json', split_path,
            RESERVOIR/'runtime/videos.json', RESERVOIR/'runtime/observations.jsonl', RESERVOIR/'training/timeline.json']
        input_paths += [dataset/view/name for view in ('dense', 'window')
                        for name in ('features.npz', 'index.jsonl', 'windows.json')]
        input_paths += [p/name for p in baseline_paths.values() for name in ('predictions_by_video.json', 'strict.json')]
        source_paths = {Path(__file__).resolve(), HELPERS, PRIOR, SCORER}
        for module in tuple(sys.modules.values()):
            filename = getattr(module, '__file__', None)
            if filename:
                path = Path(filename).resolve()
                if path.suffix == '.py' and (path.is_relative_to(BASE) or path.is_relative_to(NEW)):
                    source_paths.add(path)
        seal = dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
            prediction_sha256={arm: sha(args.output/arm/'predictions_by_video.json') for arm in arms},
            input_sha256={path_key(p): sha(p) for p in input_paths}, weights_sha256=weights,
            source_sha256={path_key(p): sha(p) for p in sorted(source_paths)},
            protocol_sha256=sha(EXP/'protocol_v001.json'), prior_config=config.__dict__,
            baseline_candidate_frame_pts_xy_exact=True, neutral_all_event_fields_exact=True,
            event_timeline_parsed_before_prediction_seal=False, new_scoring_runs_planned=4)
        save(args.output/'prediction_seal.json', seal)
        status['phase'] = 'predictions_sealed_before_scoring'
        save(args.output/'run_status.json', status)
        log(dict(phase=status['phase'], prediction_sha256=seal['prediction_sha256']))

        # This is deliberately the first timeline read and evaluator import.
        scorer = module_from_path('table_potential_temporal_evaluator', SCORER)
        timeline = read(RESERVOIR/'training/timeline.json')
        require(set(scorer.validate_timeline(timeline)) == allowed, 'Timeline scope differs')
        baselines = {chain: read(path/'strict.json') for chain, path in baseline_paths.items()}
        for chain, result in baselines.items():
            require(result['eligible_positive_events'] == 680 and result['tolerance_seconds'] == 0.,
                    'Baseline scorer conditions changed')
            scored = defaultdict(list)
            for event in result['event_outcomes']:
                scored[event['clip_id']].append(event)
            for vid in allowed:
                require(identity(scored[vid]) == identity(references[chain][vid]), 'Baseline score/output mismatch')
        details, comparisons, gates = {}, {}, {}
        for arm, rows in arms.items():
            require(sha(args.output/arm/'predictions_by_video.json') == seal['prediction_sha256'][arm],
                    'Prediction changed after sealing')
            predictions = [dict(**{k: v for k, v in event.items() if k not in ('clip_id', 'native_frame_id')},
                                clip_id=row['video_id'], native_frame_id=event['frame_id'])
                           for row in rows for event in row['events']]
            result = scorer.evaluate(timeline, predictions, 0.)
            status['scoring_runs'] += 1
            require(result['eligible_positive_events'] == 680, 'Eligible GT count changed')
            save(args.output/arm/'strict.json', result)
            details[arm] = result
            baseline = baselines[arm.split('/')[0]]
            change = difference(baseline, result)
            change.update(fp_changes(baseline, result), per_source=source_changes(baseline, result))
            comparisons[arm] = change
            baseline_tp = baseline['metrics_on_evaluable_regions']['tp']
            retained_fraction = (baseline_tp-change['lost'])/baseline_tp
            improved_sources = sum(r['delta']['f1'] > 1e-12 for r in change['per_source'])
            gates[arm] = dict(f1_gain_percentage_points=100*change['delta']['f1'],
                baseline_tp_retention=retained_fraction, improved_source_groups=improved_sources,
                f1_gain_at_least_half_point=change['delta']['f1'] >= .005-1e-12,
                baseline_tp_retention_at_least_99_percent=retained_fraction >= .99-1e-12,
                at_least_three_sources_improved=improved_sources >= 3)
            gates[arm]['passed'] = all(gates[arm][key] for key in
                ('f1_gain_at_least_half_point', 'baseline_tp_retention_at_least_99_percent',
                 'at_least_three_sources_improved'))
            save(args.output/'run_status.json', status)
            log(dict(scored_arm=arm, metrics=result['metrics_on_evaluable_regions'], gate=gates[arm]))
        require(status['scoring_runs'] == 4, 'Expected exactly four new strict scores')
        aggregated = {}
        for chain in baseline_paths:
            rows = [r for r in diagnostics if r['chain'] == chain]
            counts = Counter()
            window_counts = Counter()
            gap_counts = Counter()
            frame_counts = {kind: Counter() for kind in ('candidates', 'baseline_outputs')}
            for row in rows:
                for key in ('dense_candidates', 'spatially_rejected_candidates', 'table_class_dense_candidates',
                            'spatially_rejected_table_class_candidates', 'dense_events', 'window_events',
                            'union_events', 'final_events'):
                    counts[key] += row['pre'][key]
                window_counts.update(row['pre']['window_counts'])
                g = row['pre']['gap']
                for key in ('proposal_count', 'table_class_count', 'spatially_rejected'):
                    gap_counts[key] += g[key]
                for key in ('accepted_ids', 'baseline_accepted_ids', 'newly_admitted_ids', 'no_longer_admitted_ids'):
                    gap_counts[key+'_count'] += len(g[key])
                for kind in frame_counts:
                    frame_counts[kind].update(row['current_frame_diagnostic'][kind])
            aggregated[chain] = dict(pre_selection=dict(counts), window_selection=dict(window_counts),
                gap_admission=dict(gap_counts), current_frame_diagnostic={k: dict(v) for k, v in frame_counts.items()},
                baseline_predictions=sum(r['baseline_final_events'] for r in rows),
                post_rejected=sum(r['post']['baseline_events']-r['post']['selected_events'] for r in rows))
        report = dict(schema='table_prior_conditional_potential_result.v1',
            baseline={chain: compact(result) for chain, result in baselines.items()},
            results={arm: compact(result) for arm, result in details.items()},
            versus_baseline=comparisons, budget_gates=gates,
            lightweight_detector_retraining_resource_gate_passed=any(g['passed'] for g in gates.values()),
            scope='Privileged table-GT fixed-prior diagnostic on repeatedly used source-held-out development121; no deployment or independent generalization claim',
            usable_table_videos=sum(p[0]['usable'] for p in priors.values()),
            table_prior_reasons=dict(Counter(p[0]['reason'] for p in priors.values())),
            diagnostics=aggregated,
            table_variability={vid: table_variability(evidence[vid], priors[vid][0]) for vid in sorted(allowed)},
            scoring_runs=4, baseline_scoring_runs=0, baseline_scores_reused=True,
            protected33_used=False, public15_used=False, training_fits=0, image_model_forwards=0,
            baseline_candidate_frame_pts_xy_exact=True, neutral_all_event_fields_exact=True,
            cached_decision_seconds={chain: {key: sum(r[key] for r in timing if r['chain'] == chain)
                for key in ('cached_baseline_seconds', 'model_decision_seconds', 'gap_seconds',
                            'neutral_check_seconds', 'post_gate_seconds', 'pre_gate_seconds')}
                for chain in baseline_paths},
            timing_scope='CPU cached model/selection replay; never full inference FPS',
            prediction_seal_sha256=sha(args.output/'prediction_seal.json'),
            protocol_sha256=seal['protocol_sha256'], evaluator_sha256=sha(SCORER))
        save(args.output/'report.json', report)
        save(EXP/'analysis/potential_result_v001.json', report)
        status.update(completed=True, exit_code=0, phase='completed')
        log(dict(completed=True, scoring_runs=4,
                 resource_gate_passed=report['lightweight_detector_retraining_resource_gate_passed']))
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc(), phase='failed')
        log(dict(error=status['error']))
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(args.output/'run_status.json', status)
        (args.output/'exit_code.txt').write_text(str(status['exit_code'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
