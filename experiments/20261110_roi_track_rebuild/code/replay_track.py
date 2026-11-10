"""Rebuild P1, both event windows and gaps after fixed component-track repairs."""
import argparse
from copy import deepcopy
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

CONTROL = 'CHANNEL_CONTROL'
ASSOCIATION = EXP / 'versions/v001/participant/pingpang/participant/roi_track_v001/association.py'


def window_identity(windows):
    keys = ('window_index', 'center_row_index', 'member_rows', 'center_frame',
            'start_time', 'end_time', 'segment_id')
    return [tuple(w[k] for k in keys) for w in windows]


def patched(rows, edits):
    result = deepcopy(rows)
    updated = set()
    for row in result:
        frame = row['native_frame']
        if frame in edits:
            old = row['detection']
            fixed.require(not row['center_is_padding'] and (old is None or old['conf'] < .75),
                          'Repair attempted to replace a reliable or padded point')
            row['detection'] = dict(edits[frame])
            updated.add(frame)
    fixed.require(updated == set(edits), 'Repair frame absent from original support')
    return result


def run(args):
    import torch
    torch.set_num_threads(1)
    allowed, videos, folds, priors, config, table, digests = fixed.load_fixed_inputs()
    runtime = ROOT / 'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.channel_adaptation_v001.selector import replace_observations
    from participant.channel_adaptation_v001.inputs import build_view_inputs
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime
    h = fixed.h
    observations = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    channels = h.grouped_jsonl(h.PROBE / 'native_frame_channels.jsonl', allowed)
    reference = {r['video_id']: r['events'] for r in fixed.read(fixed.TABLE_RUN / 'LOFO/CHANNEL/predictions_by_video.json')}
    dense, window = (adapt.load_dataset(adapt.EXP / 'runs/dataset_v002' / kind) for kind in ('dense', 'window'))
    weights = fixed.read(adapt.EXP / 'runs/evaluation_v001/prediction_seal.json')['weights_sha256']
    association = h.load_module('fixed_roi_track_association', ASSOCIATION)
    for path in (Path(__file__), ASSOCIATION, EXP / 'protocol_v001.json', args.plan,
                 h.PROBE / 'native_frame_channels.jsonl', h.PROBE / 'window_channels.jsonl'):
        fixed.tracked(path, digests)
    plan = fixed.read(args.plan)
    reports = {}
    if args.probe_results:
        fixed.tracked(args.probe_results, digests)
        summary_path = args.probe_results.parent / 'summary.json'
        summary = fixed.read(summary_path)
        fixed.require(summary['plan_sha256'] == fixed.sha(args.plan)
                      and summary['result_sha256'] == fixed.sha(args.probe_results)
                      and summary['completed'], 'Probe evidence differs or is incomplete')
        fixed.tracked(summary_path, digests)
        roi = adapt.lines(args.probe_results)
        full = association.full_results_from_cache(plan, h.PROBE / 'window_channels.jsonl')
        reports['FULL_COMPONENT_TRACK'] = association.collect_edits(plan, full, arm='full')
        reports['ROI_COMPONENT_TRACK'] = association.collect_edits(plan, roi, arm='roi')
        for report in reports.values():
            fixed.require(set(report['edits_by_video']) <= allowed, 'Non-development repair')
    predictions = {arm: [] for arm in (CONTROL, *reports)}
    changes = []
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
            video, original = videos[vid], observations[vid]
            augmented, _ = replace_observations(video, original, channels[vid])
            cached = adapt.prepare_inputs(dense, window, vid, 'augmented')[:3]
            # One zero-edit rebuild verifies the full proposed input path, not
            # merely reusing cached features and assuming it is equivalent.
            anchors = h.replay_capture(video, original, args.output / 'capture_control')
            view = build_view_inputs(video, original, augmented, anchors, view='augmented')
            rebuilt = view['inputs'], view['window_rows'], view['window_windows']
            fixed.require(np.array_equal(rebuilt[0][1], cached[0][1])
                          and np.array_equal(rebuilt[0][2], cached[0][2])
                          and window_identity(rebuilt[0][3]) == window_identity(cached[0][3])
                          and rebuilt[1] == cached[1]
                          and window_identity(rebuilt[2]) == window_identity(cached[2])
                          and [(c['candidate_id'], c['center_observation'], c['sources']) for c in rebuilt[0][0]]
                          == [(c['candidate_id'], c['center_observation'], c['sources']) for c in cached[0][0]],
                          'Zero-edit complete inputs changed: ' + vid)
            base_head = model.predict_prepared(*rebuilt)
            base_events, _ = table(gap.apply(video, original, base_head['events'])['events'], priors[vid], config)
            fixed.require(adapt.identity(base_events) == adapt.identity(reference[vid]), 'Control output differs: ' + vid)
            predictions[CONTROL].append(dict(video_id=vid, events=base_events))
            for arm, report in reports.items():
                edits = report['edits_by_video'].get(vid, {})
                if not edits:
                    events = base_events
                else:
                    before, after = patched(original, edits), patched(augmented, edits)
                    new_anchors = h.replay_capture(video, before, args.output / 'capture' / arm)
                    prepared = build_view_inputs(video, before, after, new_anchors, view='augmented')
                    head = model.predict_prepared(prepared['inputs'], prepared['window_rows'], prepared['window_windows'])
                    events, _ = table(gap.apply(video, before, head['events'])['events'], priors[vid], config)
                    changes.append(dict(arm=arm, video_id=vid, repaired_frames=sorted(edits),
                        candidates_before=len(rebuilt[0][0]), candidates_after=len(prepared['inputs'][0]),
                        parent_rows_before=len(rebuilt[1]), parent_rows_after=len(prepared['window_rows']),
                        anchors_before=len(anchors), anchors_after=len(new_anchors)))
                predictions[arm].append(dict(video_id=vid, events=events))
        print(f'fold {fid:02d} complete', flush=True)
    hashes = {}
    for arm, rows in predictions.items():
        (args.output / arm).mkdir()
        fixed.write_predictions(args.output / arm, rows)
        hashes[arm] = fixed.sha(args.output / arm / 'predictions_by_video.json')
    fixed.write(args.output / 'prediction_seal.json', dict(prediction_sha256=hashes, input_sha256=digests,
        sealed_utc=datetime.now(timezone.utc).isoformat()))
    fixed.write(args.output / 'repairs.json', reports)
    fixed.write(args.output / 'changes.json', changes)
    summary = dict(control_exact=True, videos=121, new_training_runs=0, includes_visual_calibration=False,
                   complete_video_fps_measured=False, comparisons={})
    if args.probe_results:
        timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
        scorer = h.load_module('fixed_roi_track_temporal_score', h.SCORER)
        for metric, tolerance in (('strict', 0.), ('40ms', .04)):
            scores = {arm: score(scorer, timeline, rows, tolerance) for arm, rows in predictions.items()}
            for arm, result in scores.items():
                fixed.write(args.output / arm / f'{metric}.json', result)
            summary['comparisons'][metric] = {arm: dict(before=adapt.compact(scores[CONTROL]),
                after=adapt.compact(scores[arm]), difference=adapt.difference(scores[CONTROL], scores[arm])) for arm in reports}
    fixed.write(args.output / 'summary.json', summary)
    print(dict(control_exact=True, videos=121, arms=list(predictions), scored=bool(args.probe_results)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--probe-results', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.plan, args.output = args.plan.resolve(), args.output.resolve()
    if args.probe_results:
        args.probe_results = args.probe_results.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(completed=False, command=sys.argv, started_utc=datetime.now(timezone.utc).isoformat())
    try:
        run(args)
        status.update(completed=True, exit_code=0)
    except BaseException:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(wall_seconds=time.perf_counter() - started)
        fixed.write(args.output / 'run_status.json', status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n')


if __name__ == '__main__':
    main()
