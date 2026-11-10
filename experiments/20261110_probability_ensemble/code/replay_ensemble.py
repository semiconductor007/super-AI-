"""Fixed mean of two existing held-out dense heads through the unchanged chain."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import os
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
ROBUST = ROOT / 'experiments/20261110_sprint_robust_training'
sys.path.insert(0, str(ROOT / 'experiments/20261109_hierarchical_contact/code'))
from replay_hierarchy import adapt, fixed, score

CONTROL = 'CHANNEL_TABLE'
BALANCED = 'DENSE_SOURCE_BALANCED'
ENSEMBLE = 'DENSE_PROBABILITY_MEAN'


def checked_probabilities(values, count):
    fixed.require(values.shape == (count, 3) and np.isfinite(values).all()
                  and (values >= 0).all() and (values <= 1).all()
                  and np.allclose(values.sum(axis=1), 1., atol=1e-6),
                  'Invalid aligned three-class softmax probabilities')


def pair_summary(before, after, difference):
    old = {r['camera_family']: r for r in before['sources']}
    sources = [dict(camera_family=r['camera_family'],
                    **{f'delta_{k}': r[k] - old[r['camera_family']][k]
                       for k in ('tp', 'fp', 'fn', 'f1')}) for r in after['sources']]
    return dict(recovered=len(difference['recovered_event_ids']),
                lost=len(difference['lost_event_ids']),
                new_fp=len(difference['new_fp_predictions']),
                removed_fp=len(difference['removed_fp_predictions']),
                delta={k: after['metrics'][k] - before['metrics'][k]
                       for k in ('tp', 'fp', 'fn', 'f1')},
                delta_source_macro_f1=after['source_macro_f1'] - before['source_macro_f1'],
                source_up=sum(r['delta_f1'] > 1e-12 for r in sources),
                source_down=sum(r['delta_f1'] < -1e-12 for r in sources),
                source_same=sum(abs(r['delta_f1']) <= 1e-12 for r in sources),
                sources=sources)


def run(args):
    import torch
    torch.set_num_threads(1)
    allowed, videos, folds, priors, config, table, digests = fixed.load_fixed_inputs()
    runtime = ROOT / 'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.dense_context_v001.runtime import Runtime as DenseRuntime
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events

    protocol = fixed.read(EXP / 'protocol_v001.json')
    fixed.require(protocol['development_probe']['weights'] == [0.5, 0.5], 'Protocol changed')
    for path in (EXP / 'protocol_v001.json', Path(__file__),
                 ROBUST / 'protocol_v001.json', ROBUST / 'code/replay_source_balanced.py',
                 Path(adapt.__file__), ROOT / 'experiments/20261109_hierarchical_contact/code/replay_hierarchy.py'):
        fixed.tracked(path, digests)
    for path in sorted(runtime.joinpath('participant').rglob('*.py')):
        fixed.tracked(path, digests)
    dataset = adapt.EXP / 'runs/dataset_v002'
    for kind in ('dense', 'window'):
        for name in ('features.npz', 'index.jsonl', 'windows.json'):
            fixed.tracked(dataset / kind / name, digests)
    dense, window = (adapt.load_dataset(dataset / kind) for kind in ('dense', 'window'))
    h = fixed.h
    observations = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    reference_paths = {CONTROL: fixed.TABLE_RUN / 'LOFO/CHANNEL',
                       BALANCED: ROBUST / 'runs/replay_v001/DENSE_SOURCE_BALANCED'}
    score_reference_paths = {name: ROBUST / 'runs/replay_v001' / name for name in reference_paths}
    reference_seal = fixed.read(fixed.TABLE_RUN / 'prediction_seal.json')
    balanced_seal = fixed.read(ROBUST / 'runs/replay_v001/prediction_seal.json')
    fixed.tracked(ROBUST / 'runs/replay_v001/prediction_seal.json', digests)
    refs = {}
    for name, directory in reference_paths.items():
        expected = (reference_seal['prediction_sha256']['LOFO/CHANNEL'] if name == CONTROL
                    else balanced_seal['prediction_sha256'][BALANCED])
        fixed.tracked(directory / 'predictions_by_video.json', digests, expected)
        refs[name] = {r['video_id']: r['events'] for r in fixed.read(directory / 'predictions_by_video.json')}
        fixed.require(set(refs[name]) == allowed, 'Reference membership differs')
        for metric in ('strict', '40ms'):
            fixed.tracked(score_reference_paths[name] / f'{metric}.json', digests)
    weights = fixed.read(adapt.EXP / 'runs/evaluation_v001/prediction_seal.json')['weights_sha256']
    arms = {name: [] for name in (CONTROL, BALANCED, ENSEMBLE)}
    timings, receipts, fit_receipts = [], [], []
    probabilities_dir = args.output / 'probabilities'
    probabilities_dir.mkdir()
    for fold in folds:
        fid = fold['fold_id']
        old_d = adapt.EXP / f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
        old_w = adapt.EXP / f'runs/lofo_v001/window/folds/{fid:02d}'
        new_d = args.fit_root / f'dense/folds/{fid:02d}'
        paths = [base / name for base in (old_d, old_w) for name in ('model.pt', 'normalization.json')]
        gap_path = adapt.GAP / f'weights/fold_{fid:02d}.json'
        for path in (*paths, gap_path):
            fixed.tracked(path, digests, weights[h.relative(path)])
        for name in ('model.pt', 'normalization.json', 'membership.json', 'fit_result.json'):
            fixed.tracked(new_d / name, digests)
        receipt = fixed.read(new_d / 'fit_result.json')
        membership = fixed.read(new_d / 'membership.json')['fold']
        fixed.require(receipt['fold_id'] == fid and receipt['held_out_family'] == fold['held_out_family']
                      and receipt['epochs'] == 80 and fixed.sha(new_d / 'model.pt') == receipt['model_sha256'],
                      'Balanced member identity mismatch')
        for key in ('train_video_ids', 'held_out_video_ids'):
            fixed.require(set(membership[key]) == set(fold[key]), 'Balanced member source isolation differs')
        fixed.require(not set(membership['train_video_ids']) & set(membership['held_out_video_ids']), 'Source overlap')
        fixed.require(fixed.sha(new_d / 'normalization.json') == fixed.sha(old_d / 'normalization.json'),
                      'Normalization no longer matches the original fold')
        fit_receipts.append(dict(fold_id=fid, held_out_family=fold['held_out_family'],
                                 model_sha256=receipt['model_sha256'], reused=True))
        tick = time.perf_counter()
        model, gap = Runtime(*paths), GapRuntime(gap_path)
        baseline_load = time.perf_counter() - tick
        tick = time.perf_counter()
        second = DenseRuntime(new_d / 'model.pt', new_d / 'normalization.json')
        extra_load = time.perf_counter() - tick
        for vid in sorted(fold['held_out_video_ids']):
            inputs, parent_rows, parent_windows = adapt.prepare_inputs(dense, window, vid, 'augmented')
            pool, sequence, summary, contexts, _ = inputs
            candidate_ids = [r['candidate_id'] for r in pool]
            fixed.require(len(set(candidate_ids)) == len(candidate_ids), 'Duplicate candidate identity')
            tick = time.perf_counter()
            original = model.predict_prepared(inputs, parent_rows, parent_windows)
            original_seconds = time.perf_counter() - tick
            tick = time.perf_counter()
            balanced = second.probabilities(sequence, summary, contexts)
            extra_dense_seconds = time.perf_counter() - tick
            first = original['probabilities']
            checked_probabilities(first, len(pool))
            checked_probabilities(balanced, len(pool))
            tick = time.perf_counter()
            averaged = 0.5 * (first.astype(np.float64) + balanced.astype(np.float64))
            average_seconds = time.perf_counter() - tick
            checked_probabilities(averaged, len(pool))
            all_probabilities = {CONTROL: first, BALANCED: balanced, ENSEMBLE: averaged}
            nomination_counts, final_counts, post_seconds = {}, {}, {}
            for name, values in all_probabilities.items():
                tick = time.perf_counter()
                if name == CONTROL:
                    union = original['events']
                    nominations = original['dense_events']
                else:
                    nominations = select_events(pool, values, minimum_separation_seconds=model.minimum_separation_seconds)
                    union = combine_events(nominations, original['window_events'],
                                           minimum_separation_seconds=model.minimum_separation_seconds)
                added = gap.apply(videos[vid], observations[vid], union)
                events, _ = table(added['events'], priors[vid], config)
                arms[name].append(dict(video_id=vid, events=events))
                nomination_counts[name], final_counts[name] = len(nominations), len(events)
                post_seconds[name] = time.perf_counter() - tick
                if name in refs:
                    fixed.require(adapt.identity(events) == adapt.identity(refs[name][vid]),
                                  f'{name} frame/PTS/XY mismatch: {vid}')
            prob_path = probabilities_dir / f'{vid}.npz'
            np.savez_compressed(prob_path, original=first, source_balanced=balanced, average=averaged,
                                candidate_ids=np.asarray(candidate_ids, dtype='U'),
                                frames=np.asarray([r['native_frame'] for r in pool], dtype=np.int64))
            receipts.append(dict(video_id=vid, fold_id=fid, candidates=len(pool),
                                 raw_class_disagreements=int(np.sum(first.argmax(1) != balanced.argmax(1))),
                                 dense_nominations=nomination_counts, final_outputs=final_counts,
                                 probability_sha256=fixed.sha(prob_path)))
            timings.append(dict(video_id=vid, fold_id=fid, baseline_dense_window_seconds=original_seconds,
                                extra_dense_seconds=extra_dense_seconds, averaging_seconds=average_seconds,
                                post_seconds=post_seconds))
        receipts.append(dict(fold_id=fid, baseline_load_seconds=baseline_load,
                             extra_dense_load_seconds=extra_load, record_type='fold_load'))
        print(f'fold {fid:02d} complete; both single-model frame/PTS/XY references exact', flush=True)
    fixed.require(all({r['video_id'] for r in rows} == allowed for rows in arms.values()), 'Output scope differs')
    hashes = {}
    for name, rows in arms.items():
        out = args.output / name
        out.mkdir()
        fixed.write_predictions(out, rows)
        hashes[name] = fixed.sha(out / 'predictions_by_video.json')
    fixed.write(args.output / 'prediction_seal.json', dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
        prediction_sha256=hashes, input_sha256=digests, both_single_models_frame_pts_xy_exact=True,
        development_videos=121, new_training_runs=0))
    fixed.write(args.output / 'candidate_receipts.json', receipts)
    fixed.write(args.output / 'timings.json', timings)
    fixed.write(args.output / 'reused_fit_receipts.json', fit_receipts)
    timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
    scorer = h.load_module('fixed_dense_ensemble_temporal_evaluator', h.SCORER)
    result = dict(schema='dense_probability_mean_result.v1', development_videos=121, source_folds=10,
                  new_training_runs=0, reused_balanced_dense_fits=10, both_single_models_frame_pts_xy_exact=True,
                  probability_mean_weights=[0.5, 0.5], comparisons={}, input_sha256=digests,
                  protected33_used=False, external130_used=False, public15_used=False)
    pairs = ((CONTROL, BALANCED), (CONTROL, ENSEMBLE), (BALANCED, ENSEMBLE))
    for metric, tolerance in (('strict', 0.), ('40ms', .04)):
        scores = {name: score(scorer, timeline, rows, tolerance) for name, rows in arms.items()}
        compact = {name: adapt.compact(value) for name, value in scores.items()}
        for name, value in scores.items():
            fixed.write(args.output / name / f'{metric}.json', value)
        for name, path in score_reference_paths.items():
            fixed.require(compact[name] == adapt.compact(fixed.read(path / f'{metric}.json')),
                          f'{name} {metric} reference score mismatch')
        differences = {f'{before}__{after}': h.outcome_difference(scores[before], scores[after])
                       for before, after in pairs}
        fixed.write(args.output / f'{metric}_differences.json', differences)
        result['comparisons'][metric] = dict(arms=compact, pairs={
            f'{before}__{after}': pair_summary(compact[before], compact[after], differences[f'{before}__{after}'])
            for before, after in pairs})
        print(metric, {name: value['metrics'] for name, value in compact.items()}, flush=True)
    result['cost'] = dict(scope='CPU cached features and event models only; not complete video inference FPS',
        cpu_threads=torch.get_num_threads(), videos=121,
        candidates=sum(r.get('candidates', 0) for r in receipts),
        raw_class_disagreements=sum(r.get('raw_class_disagreements', 0) for r in receipts),
        baseline_dense_window_seconds=sum(r['baseline_dense_window_seconds'] for r in timings),
        extra_dense_seconds=sum(r['extra_dense_seconds'] for r in timings),
        averaging_seconds=sum(r['averaging_seconds'] for r in timings),
        extra_dense_load_seconds=sum(r.get('extra_dense_load_seconds', 0.) for r in receipts))
    pair = result['comparisons']['strict']['pairs'][f'{CONTROL}__{ENSEMBLE}']
    result['strict_net_improvement'] = pair['delta']['f1'] > 0
    fixed.write(args.output / 'summary.json', result)
    # Small shared result: raw candidate scores, identities and detailed event differences stay in runs.
    shared = {k: v for k, v in result.items() if k != 'input_sha256'}
    shared.update(run=h.relative(args.output), protocol_sha256=fixed.sha(EXP / 'protocol_v001.json'),
                  source_sha256=fixed.sha(Path(__file__)), prediction_sha256=hashes)
    fixed.write(EXP / 'analysis/result_v001.json', shared)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--fit-root', type=Path, default=ROBUST / 'runs/lofo_resume_v001')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.fit_root = args.fit_root.resolve()
    args.output = args.output.resolve()
    fixed.require(args.output.is_relative_to(EXP / 'runs'), 'Output must remain inside this experiment runs')
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(),
                  completed=False, command=sys.argv, training_runs=0, protected33_used=False,
                  public15_used=False, external130_used=False, server_connections=0)
    fixed.write(args.output / 'run_status.json', status)
    (args.output / 'executed_source.py').write_bytes(Path(__file__).read_bytes())
    try:
        run(args)
        status.update(completed=True, exit_code=0)
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - started)
        fixed.write(args.output / 'run_status.json', status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n')
