"""Paired full-frame/ROI observation replay through frozen source-held-out heads."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/20261109_hierarchical_contact/code'))
from replay_hierarchy import adapt, fixed, score
from roi_inputs import update_inputs

CONTROL = 'CHANNEL_CONTROL'
ARMS = ('FULL_WEAK', 'ROI_WEAK', 'FULL_TRIGGERED', 'ROI_TRIGGERED')


def read_edits(plan_path, result_path):
    plan = fixed.read(plan_path)
    cases = {case['case_id']: case for case in plan['cases']}
    results = adapt.lines(result_path)
    fixed.require(len(results) == len(cases) and {r['case_id'] for r in results} == set(cases),
                  'Probe case membership differs from sealed plan')
    receipt = fixed.read(result_path.parent / 'summary.json')
    fixed.require(receipt['plan_sha256'] == fixed.sha(plan_path)
                  and receipt['result_sha256'] == fixed.sha(result_path), 'Probe result receipt mismatch')
    edits = {arm: defaultdict(dict) for arm in ARMS}
    diagnostics = []
    for row in results:
        case = cases[row['case_id']]
        vid, frame = case['video_id'], case['center_frame']
        fixed.require(row['video_id'] == vid and row['center_frame'] == frame
                      and row['frames'] == case['frames'] and row['crop_xyxy'] == case['crop_xyxy'],
                      'Probe image/time alignment differs')
        for arm in ARMS:
            permitted = case['category'] == 'weak' or (
                arm.endswith('TRIGGERED') and case['category'] == 'suspect')
            if not permitted:
                continue
            point = row['arms']['roi' if arm.startswith('ROI') else 'full']['center']
            if point is not None and point['conf'] >= .75:
                fixed.require(frame not in edits[arm][vid], 'Duplicate target frame')
                edits[arm][vid][frame] = {k: point[k] for k in ('x', 'y', 'conf')}
        diagnostics.append(dict(case_id=row['case_id'], video_id=vid, category=case['category'],
            full_center=row['arms']['full']['center'], roi_center=row['arms']['roi']['center'],
            full_center_vs_cached_ch1=row.get('full_center_vs_cached_ch1')))
    return edits, diagnostics


def run(args):
    import torch
    torch.set_num_threads(1)
    allowed, videos, folds, priors, config, table, digests = fixed.load_fixed_inputs()
    runtime = ROOT / 'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.channel_adaptation_v001.selector import replace_observations
    from participant.channel_adaptation_v001.inputs import _features
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime

    h = fixed.h
    observations = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    channels = h.grouped_jsonl(h.PROBE / 'native_frame_channels.jsonl', allowed)
    fixed.tracked(h.PROBE / 'native_frame_channels.jsonl', digests)
    reference = {r['video_id']: r['events'] for r in fixed.read(fixed.TABLE_RUN / 'LOFO/CHANNEL/predictions_by_video.json')}
    dense, window = (adapt.load_dataset(adapt.EXP / 'runs/dataset_v002' / kind) for kind in ('dense', 'window'))
    weights = fixed.read(adapt.EXP / 'runs/evaluation_v001/prediction_seal.json')['weights_sha256']
    for path in (Path(__file__), EXP / 'code/roi_inputs.py', EXP / 'protocol_v001.json'):
        fixed.tracked(path, digests)
    edits, diagnostic = ({}, []) if args.probe_results is None else read_edits(args.plan, args.probe_results)
    if args.probe_results:
        fixed.tracked(args.plan, digests)
        fixed.tracked(args.probe_results, digests)
        fixed.require(all(set(per_video) <= allowed for per_video in edits.values()), 'Non-development edits')
    predictions = {name: [] for name in (CONTROL, *edits)}
    changes, checks = [], []
    for fold in folds:
        fid = fold['fold_id']
        paths = [base / filename for base in (
            adapt.EXP / f'runs/lofo_parallel_v001/dense/folds/{fid:02d}',
            adapt.EXP / f'runs/lofo_v001/window/folds/{fid:02d}')
            for filename in ('model.pt', 'normalization.json')]
        gap_path = adapt.GAP / f'weights/fold_{fid:02d}.json'
        for path in [*paths, gap_path]:
            fixed.tracked(path, digests, weights[h.relative(path)])
        model, gap = Runtime(*paths), GapRuntime(gap_path)
        for vid in sorted(fold['held_out_video_ids']):
            prepared = adapt.prepare_inputs(dense, window, vid, 'augmented')
            prepared = prepared[:3]
            enriched, _ = replace_observations(videos[vid], observations[vid], channels[vid])
            # Recompute from the actual observation cache once per held-out video;
            # this checks the adapter's input convention, not only event totals.
            sequence, summaries = _features(videos[vid], enriched, prepared[0][0])
            fixed.require(np.array_equal(sequence, prepared[0][1])
                          and np.array_equal(summaries, prepared[0][2]), 'Rebuilt baseline features differ: '+vid)
            no_op, report = update_inputs(videos[vid], enriched, prepared, {})
            fixed.require(no_op is prepared and not report['changed_frames'], 'No-edit view differs')
            base_head = model.predict_prepared(*prepared)
            base_added = gap.apply(videos[vid], observations[vid], base_head['events'])
            base_events, _ = table(base_added['events'], priors[vid], config)
            fixed.require(adapt.identity(base_events) == adapt.identity(reference[vid]),
                          'CHANNEL control frame/PTS/XY differs: '+vid)
            predictions[CONTROL].append(dict(video_id=vid, events=base_events))
            checks.append(dict(video_id=vid, candidates=len(prepared[0][0]), feature_arrays_exact=True,
                               control_frame_pts_xy_exact=True))
            for arm, per_video in edits.items():
                requested = per_video.get(vid, {})
                if not requested:
                    events = base_events
                else:
                    changed, receipt = update_inputs(videos[vid], enriched, prepared, requested)
                    head = model.predict_prepared(*changed)
                    added = gap.apply(videos[vid], observations[vid], head['events'])
                    events, _ = table(added['events'], priors[vid], config)
                    changes.append(dict(arm=arm, video_id=vid, **receipt,
                                        before_events=len(base_events), after_events=len(events)))
                predictions[arm].append(dict(video_id=vid, events=events))
        print(f'fold {fid:02d}: cached input features and control event identities exact', flush=True)
    output_hashes = {}
    for arm, rows in predictions.items():
        (args.output / arm).mkdir()
        fixed.write_predictions(args.output / arm, rows)
        output_hashes[arm] = fixed.sha(args.output / arm / 'predictions_by_video.json')
    fixed.write(args.output / 'prediction_seal.json', dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
        prediction_sha256=output_hashes, input_sha256=digests))
    fixed.write(args.output / 'input_checks.json', checks)
    fixed.write(args.output / 'changes.json', changes)
    fixed.write(args.output / 'probe_diagnostics.json', diagnostic)
    summary = dict(control_exact=True, videos=121, source_groups=10, new_training_runs=0,
                   ball_forward_calls=0, complete_video_fps_measured=False, comparisons={})
    if args.probe_results:
        # Labels are first consulted after sealing every paired prediction arm.
        timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
        scorer = h.load_module('roi_fixed_temporal_scorer', h.SCORER)
        for metric, tolerance in (('strict', 0.), ('40ms', .04)):
            scores = {arm: score(scorer, timeline, rows, tolerance) for arm, rows in predictions.items()}
            for arm, result in scores.items():
                fixed.write(args.output / arm / f'{metric}.json', result)
            pairs = [(CONTROL, arm) for arm in edits] + [('FULL_WEAK', 'ROI_WEAK'), ('FULL_TRIGGERED', 'ROI_TRIGGERED')]
            summary['comparisons'][metric] = {f'{a}_to_{b}': dict(
                before=adapt.compact(scores[a]), after=adapt.compact(scores[b]),
                difference=adapt.difference(scores[a], scores[b])) for a, b in pairs}
    fixed.write(args.output / 'summary.json', summary)
    print(dict(control_exact=True, videos=121, arms=list(predictions), scored=bool(args.probe_results)), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--probe-results', type=Path)
    args = parser.parse_args()
    if bool(args.plan) != bool(args.probe_results):
        parser.error('--plan and --probe-results must be supplied together')
    if args.plan:
        args.plan, args.probe_results = args.plan.resolve(), args.probe_results.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    receipt = dict(completed=False, command=sys.argv, started_utc=datetime.now(timezone.utc).isoformat())
    try:
        run(args)
        receipt.update(completed=True, exit_code=0)
    except BaseException:
        receipt.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        receipt.update(wall_seconds=time.perf_counter()-started, ended_utc=datetime.now(timezone.utc).isoformat())
        fixed.write(args.output / 'run_status.json', receipt)


if __name__ == '__main__':
    main()
