"""Compare the frozen CHANNEL_TABLE chain with and without visual scores."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

import numpy as np


EXP = Path(__file__).resolve().parents[1]
EXPERIMENTS = EXP.parent
sys.path.insert(0, str(EXPERIMENTS / '20261109_trajectory_attribution/code'))
sys.path.insert(0, str(EXPERIMENTS / '20261108_channel_event_adaptation/code'))
import evaluate_adapted as adapt
import replay_masked_table as fixed


def dense_with_visual(pool, probabilities, visual_scores, floor):
    result = probabilities.copy()
    indices = [index for index, row in enumerate(pool) if row['candidate_id'] in visual_scores]
    scores = np.asarray([visual_scores[pool[index]['candidate_id']] for index in indices], dtype=np.float64)
    if indices:
        if (scores.shape != (len(indices), 3) or not np.isfinite(scores).all()
                or (scores < 0).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5)):
            raise ValueError('Invalid visual class probabilities')
        combined = np.sqrt(np.maximum(result[indices], floor) * np.maximum(scores, floor))
        result[indices] = combined / combined.sum(axis=1, keepdims=True)
    if len(indices) != len(visual_scores):
        raise ValueError('Unexpected visual candidate ID')
    return result, len(indices)


def rotate_within_video(scores):
    """Keep a video's score distribution, while breaking time alignment."""
    items = list(scores.items())
    shift = len(items) // 2
    values = [value for _, value in items[shift:] + items[:shift]]
    return {key: value for (key, _), value in zip(items, values)}


def verify_dense_only(original, scores, separation, floor, *, hit_only=False):
    window_times = np.asarray([e['pts_seconds'] for e in original['window_events']])
    rows = {row['candidate_id']: i for i, row in enumerate(original['candidates'])}
    checked = {}
    for event in original['events']:
        if (event['selected_model'] == 'old'
                and not (np.abs(window_times - event['pts_seconds']) < separation - 1e-12).any()):
            key = event['candidate_id']
            checked[key] = scores[key]
    probabilities, count = dense_with_visual(original['candidates'], original['probabilities'], checked, floor)
    retained = []
    for event in original['events']:
        key = event['candidate_id']
        if key not in checked:
            retained.append(event)
            continue
        p = probabilities[rows[key]]
        if hit_only:
            rgb = checked[key]
            veto = p[1] > max(p[0], p[2]) and rgb[1] > max(rgb[0], rgb[2])
        else:
            veto = p[0] <= max(p[1:])
        if not veto:
            retained.append(event)
    return retained, count


def run(args):
    import torch

    torch.set_num_threads(1)
    allowed, videos, folds, priors, config, select, digests = fixed.load_fixed_inputs()
    runtime = EXPERIMENTS / ('20261108_branch_consolidation/runs/packet_v001/bundle/version/'
                             'participant/pingpang')
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime

    if args.shortlist:
        shortlist_path = EXP / 'versions/v001/participant/pingpang/participant/contact_visual_v001/shortlist.py'
        fixed.tracked(shortlist_path, digests)
        shortlist_ids = fixed.h.load_module('contact_visual_shortlist', shortlist_path).shortlist_ids
    if args.verify_dense_only:
        fixed.tracked(EXPERIMENTS / '20261109_visual_disagreement/protocol_v001.json', digests)

    floor = fixed.read(EXP / 'protocol_v001.json')['fusion']['minimum_probability']
    ref = fixed.TABLE_RUN / 'LOFO/CHANNEL'
    table_seal = fixed.read(fixed.TABLE_RUN / 'prediction_seal.json')
    fixed.tracked(ref / 'predictions_by_video.json', digests, table_seal['prediction_sha256']['LOFO/CHANNEL'])
    fixed.tracked(ref / 'strict.json', digests)
    for path in (EXP / 'protocol_v001.json', Path(__file__)):
        fixed.tracked(path, digests)
    reference = {r['video_id']: r['events'] for r in fixed.read(ref / 'predictions_by_video.json')}
    visual = {}
    if args.visual_probabilities:
        receipt_path = args.visual_probabilities.parent / 'run_status.json'
        receipt = fixed.read(receipt_path)
        if not receipt['completed'] or receipt['training_runs'] != len(folds) or any(
                receipt[key] for key in ('public15_used', 'protected33_used', 'external130_used')):
            raise ValueError('Expected a completed development121-only visual fit')
        fixed.tracked(receipt_path, digests)
        fixed.tracked(args.visual_probabilities, digests, receipt['predictions_sha256'])
        visual = fixed.read(args.visual_probabilities)
        if set(visual) != allowed or sum(map(len, visual.values())) != receipt['candidates']:
            raise ValueError('Visual score membership differs from development121')
        if args.rotate_visual:
            visual = {vid: rotate_within_video(scores) for vid, scores in visual.items()}
    dataset = adapt.EXP / 'runs/dataset_v002'
    dense, window = (adapt.load_dataset(dataset / mode) for mode in ('dense', 'window'))
    for mode in ('dense', 'window'):
        for name in ('features.npz', 'index.jsonl', 'windows.json'):
            fixed.tracked(dataset / mode / name, digests)
    seal_path = adapt.EXP / 'runs/evaluation_v001/prediction_seal.json'
    fixed.tracked(seal_path, digests)
    sealed_weights = fixed.read(seal_path)['weights_sha256']
    h = fixed.h
    observations = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    arms = {'A': [], 'B': []} if args.visual_probabilities else {'A': []}
    support = []
    for fold in folds:
        fid = fold['fold_id']
        dense_weights = adapt.EXP / f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
        window_weights = adapt.EXP / f'runs/lofo_v001/window/folds/{fid:02d}'
        paths = [base / name for base in (dense_weights, window_weights)
                 for name in ('model.pt', 'normalization.json')]
        gap_path = adapt.GAP / f'weights/fold_{fid:02d}.json'
        for path in [*paths, gap_path]:
            fixed.tracked(path, digests, sealed_weights[h.relative(path)])
        model, gap = Runtime(*paths), GapRuntime(gap_path)
        separation = model.minimum_separation_seconds
        for vid in sorted(fold['held_out_video_ids']):
            inputs, parent_rows, parent_windows = adapt.prepare_inputs(dense, window, vid, 'augmented')
            pool = inputs[0]
            original = model.predict_prepared(inputs, parent_rows, parent_windows)
            dense_events = {'A': original['dense_events']}
            union = {'A': original['events']}
            if 'B' in arms:
                scores = visual[vid]
                if args.verify_dense_only:
                    dense_events['B'] = dense_events['A']
                    union['B'], count = verify_dense_only(original, scores, separation, floor,
                                                          hit_only=args.verify_dense_only == 'hit')
                else:
                    if args.shortlist:
                        keys = shortlist_ids(pool, original['probabilities'], original['dense_events'],
                                             original['window_events'], separation,
                                             include_boundary=args.shortlist == 'inclusive')
                        scores = {key: scores[key] for key in keys}
                    probabilities, count = dense_with_visual(pool, original['probabilities'], scores, floor)
                    dense_events['B'] = select_events(pool, probabilities, minimum_separation_seconds=separation)
                    union['B'] = combine_events(dense_events['B'], original['window_events'],
                                                minimum_separation_seconds=separation)
            gap_events = {}
            for arm in arms:
                added = gap.apply(videos[vid], observations[vid], union[arm])
                gap_events[arm] = added['events']
                final, _ = select(gap_events[arm], priors[vid], config)
                arms[arm].append({'video_id': vid, 'events': final})
            if adapt.identity(arms['A'][-1]['events']) != adapt.identity(reference[vid]):
                raise ValueError(f'Frozen CHANNEL_TABLE baseline did not reproduce on {vid}')
            if 'B' in arms:
                support.append(dict(video_id=vid, candidates=len(pool), applied=count,
                    dense_changed=adapt.identity(dense_events['A']) != adapt.identity(dense_events['B']),
                    union_changed=adapt.identity(union['A']) != adapt.identity(union['B']),
                    gap_changed=adapt.identity(gap_events['A']) != adapt.identity(gap_events['B']),
                    final_changed=adapt.identity(arms['A'][-1]['events']) != adapt.identity(arms['B'][-1]['events'])))
        print(f'Fold {fid:02d} complete', flush=True)

    timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
    scorer = h.load_module('visual_temporal_evaluator', h.SCORER)
    strict = {}
    for name, rows in arms.items():
        out = args.output / name
        out.mkdir()
        fixed.write_predictions(out, rows)
        strict[name] = h.score_predictions(scorer, timeline, rows)
        fixed.write(out / 'strict.json', strict[name])
    if adapt.compact(strict['A']) != adapt.compact(fixed.read(ref / 'strict.json')):
        raise ValueError('Frozen CHANNEL_TABLE strict score did not reproduce')
    summary = dict(arms={name: adapt.compact(result) for name, result in strict.items()},
                   control_frame_pts_xy_exact=True, visual_scores_rotated=args.rotate_visual,
                   shortlist=args.shortlist, verify_dense_only=args.verify_dense_only, input_sha256=digests)
    if 'B' in arms:
        summary.update(difference=h.outcome_difference(strict['A'], strict['B']),
                       visual_scores_sha256=fixed.sha(args.visual_probabilities), support=support)
    fixed.write(args.output / 'summary.json', summary)
    print({name: value['metrics'] for name, value in summary['arms'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual-probabilities', type=Path)
    parser.add_argument('--rotate-visual', action='store_true', help='Diagnose time alignment using within-clip rotated scores')
    parser.add_argument('--shortlist', nargs='?', const='inclusive', choices=('inclusive', 'conflict'),
                        help='Limit visual scores to trajectory-selected candidates')
    parser.add_argument('--verify-dense-only', nargs='?', const='all', choices=('all', 'hit'),
                        help='Use RGB as a verifier for uncorroborated dense events')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if (args.rotate_visual or args.shortlist or args.verify_dense_only) and not args.visual_probabilities:
        parser.error('Visual evaluation flags require --visual-probabilities')
    if args.verify_dense_only and (args.shortlist or args.rotate_visual):
        parser.error('Dense-only verification uses the unmodified, aligned visual scores')
    if args.visual_probabilities:
        args.visual_probabilities = args.visual_probabilities.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status_path = args.output / 'run_status.json'
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), completed=False,
                  command=sys.argv, protected33_used=False, public15_used=False, external130_used=False)
    fixed.write(status_path, status)
    try:
        run(args)
        status.update(completed=True, exit_code=0)
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter()-started)
        fixed.write(status_path, status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()
