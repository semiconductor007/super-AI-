"""Replay two dense refits through the frozen development121 event chain."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

import numpy as np


EXP = Path(__file__).resolve().parents[1]
EXPERIMENTS = EXP.parent
sys.path.insert(0, str(EXPERIMENTS / '20261109_contact_visual_evidence/code'))
from replay_visual_pair import adapt, fixed

CONTROL = 'CHANNEL_TABLE'
REFITS = ('flat', 'hierarchical')


def load_refits(fit_root, folds, allowed, digests):
    scores, counts = {}, {}
    for arm in REFITS:
        run = fit_root / arm
        receipt_path = run / 'run_status.json'
        receipt = fixed.read(receipt_path)
        flags = ('protected33_used', 'public15_used', 'external130_used')
        if (not receipt['completed'] or receipt['training_runs'] != len(folds)
                or any(receipt[key] for key in flags)):
            raise ValueError(f'{arm}: expected a completed 121-only source-held-out fit')
        path = run / 'probabilities_by_video.json'
        fixed.tracked(receipt_path, digests)
        fixed.tracked(path, digests, receipt['predictions_sha256'])
        scores[arm] = fixed.read(path)
        counts[arm] = receipt['candidates']
        if set(scores[arm]) != allowed or sum(map(len, scores[arm].values())) != counts[arm]:
            raise ValueError(f'{arm}: score receipt and candidate membership differ')
    return scores, counts


def ordered_scores(pool, scores):
    keys = [row['candidate_id'] for row in pool]
    if len(keys) != len(scores) or set(keys) != set(scores):
        raise ValueError('Refit score IDs differ from the frozen augmented candidate pool')
    values = np.asarray([scores[key] for key in keys], dtype=np.float64)
    return values if keys else values.reshape(0, 3)


def missed_diagnostics(timeline, baseline, variants, gates):
    """Partition strict misses by the original dense gate, before final scoring."""
    missed = set(baseline['missed_event_ids'])
    matched = {arm: {pair['event_id'] for pair in score['matching']['pairs']}
               for arm, score in variants.items()}
    cases = []
    for clip in timeline['clips']:
        vid = clip['clip_id']
        frames, old, passing = gates[vid]
        for event in clip['events']:
            eid = event['event_id']
            if eid not in missed:
                continue
            start, stop = event['frame_interval']
            inside = (frames >= start) & (frames <= stop)
            p = old[inside]
            if not len(p):
                reason = 'no_dense_candidate'
            else:
                other = p[:, 1:].max(axis=1)
                margins = np.log(np.maximum(p[:, 0], 1e-30)) - np.log(np.maximum(other, 1e-30))
                best = p[int(margins.argmax())]
                reason = ('dense_touch_already_eligible' if (p[:, 0] > other).any()
                          else 'dense_rejected_background' if best[2] > best[1]
                          else 'dense_rejected_racket')
            cases.append(dict(event_id=eid, video_id=vid, source=clip['camera_family'], baseline_dense_gate=reason,
                              refits={arm: dict(dense_gate_passed=bool(passing[arm][inside].any()),
                                               recovered=eid in ids)
                                      for arm, ids in matched.items()}))
    if {case['event_id'] for case in cases} != missed:
        raise ValueError('Baseline misses could not be joined to their frozen reference intervals')
    groups = defaultdict(list)
    for case in cases:
        groups[case['baseline_dense_gate']].append(case)
    summary = {reason: dict(count=len(group), sources=dict(Counter(case['source'] for case in group)),
                            refits={arm: {field: sum(case['refits'][arm][field] for case in group)
                                          for field in ('dense_gate_passed', 'recovered')}
                                    for arm in matched})
               for reason, group in sorted(groups.items())}
    return summary, cases


def score(scorer, timeline, rows, tolerance):
    predictions = [dict(event, clip_id=row['video_id'], native_frame_id=event['frame_id'])
                   for row in rows for event in row['events']]
    return scorer.evaluate(timeline, predictions, tolerance)


def run(args):
    import torch

    torch.set_num_threads(1)
    allowed, videos, folds, priors, config, table, digests = fixed.load_fixed_inputs()
    runtime = EXPERIMENTS / ('20261108_branch_consolidation/runs/packet_v001/bundle/version/'
                             'participant/pingpang')
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime

    ref = fixed.TABLE_RUN / 'LOFO/CHANNEL'
    table_seal = fixed.read(fixed.TABLE_RUN / 'prediction_seal.json')
    fixed.tracked(ref / 'predictions_by_video.json', digests, table_seal['prediction_sha256']['LOFO/CHANNEL'])
    fixed.tracked(ref / 'strict.json', digests)
    fixed.tracked(Path(__file__).resolve(), digests)
    reference = {row['video_id']: row['events'] for row in fixed.read(ref / 'predictions_by_video.json')}
    scores, counts = load_refits(args.fit_root, folds, allowed, digests) if args.fit_root else ({}, {})
    arms = {name: [] for name in (CONTROL, *scores)}
    dataset = adapt.EXP / 'runs/dataset_v002'
    dense, window = (adapt.load_dataset(dataset / kind) for kind in ('dense', 'window'))
    for kind in ('dense', 'window'):
        for name in ('features.npz', 'index.jsonl', 'windows.json'):
            fixed.tracked(dataset / kind / name, digests)
    seal_path = adapt.EXP / 'runs/evaluation_v001/prediction_seal.json'
    fixed.tracked(seal_path, digests)
    weights = fixed.read(seal_path)['weights_sha256']
    h = fixed.h
    observations = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    gates, candidate_count = {}, 0
    for fold in folds:
        fid = fold['fold_id']
        dense_weights = adapt.EXP / f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
        window_weights = adapt.EXP / f'runs/lofo_v001/window/folds/{fid:02d}'
        paths = [base / name for base in (dense_weights, window_weights)
                 for name in ('model.pt', 'normalization.json')]
        gap_path = adapt.GAP / f'weights/fold_{fid:02d}.json'
        for path in [*paths, gap_path]:
            fixed.tracked(path, digests, weights[h.relative(path)])
        model, gap = Runtime(*paths), GapRuntime(gap_path)
        separation = model.minimum_separation_seconds
        for vid in sorted(fold['held_out_video_ids']):
            inputs, parent_rows, parent_windows = adapt.prepare_inputs(dense, window, vid, 'augmented')
            pool = inputs[0]
            original = model.predict_prepared(inputs, parent_rows, parent_windows)
            unions = {CONTROL: original['events']}
            passing = {}
            for arm in scores:
                probabilities = ordered_scores(pool, scores[arm][vid])
                dense_events = select_events(pool, probabilities, minimum_separation_seconds=separation)
                unions[arm] = combine_events(dense_events, original['window_events'],
                                              minimum_separation_seconds=separation)
                passing[arm] = probabilities[:, 0] > probabilities[:, 1:].max(axis=1)
            for arm, events in unions.items():
                added = gap.apply(videos[vid], observations[vid], events)
                final, _ = table(added['events'], priors[vid], config)
                arms[arm].append({'video_id': vid, 'events': final})
            if adapt.identity(arms[CONTROL][-1]['events']) != adapt.identity(reference[vid]):
                raise ValueError(f'Frozen CHANNEL_TABLE baseline did not reproduce on {vid}')
            gates[vid] = (np.asarray([row['native_frame'] for row in pool]), original['probabilities'], passing)
            candidate_count += len(pool)
        print(f'Fold {fid:02d} complete', flush=True)
    if any(count != candidate_count for count in counts.values()):
        raise ValueError('Refit receipt did not cover every frozen augmented candidate')

    outputs = {}
    for arm, rows in arms.items():
        out = args.output / arm
        out.mkdir()
        fixed.write_predictions(out, rows)
        outputs[arm] = fixed.sha(out / 'predictions_by_video.json')
    fixed.write(args.output / 'prediction_seal.json', dict(prediction_sha256=outputs, input_sha256=digests))

    timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
    scorer = h.load_module('hierarchy_temporal_evaluator', h.SCORER)
    summary = dict(development_videos=len(allowed), augmented_candidates=candidate_count,
                   control_frame_pts_xy_exact=True, input_sha256=digests, comparisons={})
    for name, tolerance in (('strict', 0.0), ('40ms', .04)):
        results = {arm: score(scorer, timeline, rows, tolerance) for arm, rows in arms.items()}
        for arm, result in results.items():
            fixed.write(args.output / arm / f'{name}.json', result)
        if name == 'strict':
            if adapt.compact(results[CONTROL]) != adapt.compact(fixed.read(ref / 'strict.json')):
                raise ValueError('Frozen CHANNEL_TABLE strict score did not reproduce')
            diagnostics, cases = missed_diagnostics(timeline, results[CONTROL],
                                                      {arm: results[arm] for arm in scores}, gates)
            fixed.write(args.output / 'strict_missed_dense_gate.json', cases)
            summary['strict_missed_dense_gate'] = diagnostics
        comparisons = [(CONTROL, arm) for arm in scores]
        if scores:
            comparisons.append(REFITS)
        diffs = {f'{before}_to_{after}': h.outcome_difference(results[before], results[after])
                 for before, after in comparisons}
        fixed.write(args.output / f'{name}_paired_differences.json', diffs)
        summary['comparisons'][name] = dict(arms={arm: adapt.compact(value) for arm, value in results.items()},
            pairs={key: dict(recovered=len(d['recovered_event_ids']), lost=len(d['lost_event_ids']),
                             new_fp=len(d['new_fp_predictions']), removed_fp=len(d['removed_fp_predictions']))
                   for key, d in diffs.items()})
    fixed.write(args.output / 'summary.json', summary)
    for name, result in summary['comparisons'].items():
        print(name, {arm: value['metrics'] for arm, value in result['arms'].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit-root', type=Path, help='Paired refit root; omit for a frozen-control check')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.fit_root:
        args.fit_root = args.fit_root.resolve()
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
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - started)
        fixed.write(status_path, status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n', encoding='ascii')


if __name__ == '__main__':
    main()
