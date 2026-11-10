"""Freeze predictions, reproduce CHANNEL_TABLE, then score 121-only decoding arms."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/20261109_hierarchical_contact/code'))
from replay_hierarchy import adapt, fixed, score
from decoding import decode

CONTROL = 'CHANNEL_TABLE'
ARMS = {'LATE_ONLY': (True, False), 'BINARY_ONLY': (False, True), 'LATE_BINARY': (True, True)}


def run(output):
    import torch
    torch.set_num_threads(1)
    allowed, videos, folds, priors, config, table, digests = fixed.load_fixed_inputs()
    runtime = ROOT / 'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime

    for path in [EXP / 'protocol_v001.json', Path(__file__), EXP / 'code/decoding.py']:
        fixed.tracked(path, digests)
    ref = fixed.TABLE_RUN / 'LOFO/CHANNEL'
    table_seal = fixed.read(fixed.TABLE_RUN / 'prediction_seal.json')
    fixed.tracked(ref / 'predictions_by_video.json', digests, table_seal['prediction_sha256']['LOFO/CHANNEL'])
    fixed.tracked(ref / 'strict.json', digests)
    reference = {r['video_id']: r['events'] for r in fixed.read(ref / 'predictions_by_video.json')}
    dataset = adapt.EXP / 'runs/dataset_v002'
    dense, window = (adapt.load_dataset(dataset / kind) for kind in ('dense', 'window'))
    for kind in ('dense', 'window'):
        for name in ('features.npz', 'index.jsonl', 'windows.json'):
            fixed.tracked(dataset / kind / name, digests)
    weights = fixed.read(adapt.EXP / 'runs/evaluation_v001/prediction_seal.json')['weights_sha256']
    h = fixed.h
    observations = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    arms = {name: [] for name in (CONTROL, *ARMS)}
    receipts = []
    for fold in folds:
        fid = fold['fold_id']
        dw = adapt.EXP / f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'
        ww = adapt.EXP / f'runs/lofo_v001/window/folds/{fid:02d}'
        paths = [base / name for base in (dw, ww) for name in ('model.pt', 'normalization.json')]
        gap_path = adapt.GAP / f'weights/fold_{fid:02d}.json'
        for path in [*paths, gap_path]:
            fixed.tracked(path, digests, weights[h.relative(path)])
        model, gap = Runtime(*paths), GapRuntime(gap_path)
        for vid in sorted(fold['held_out_video_ids']):
            inputs, parent_rows, parent_windows = adapt.prepare_inputs(dense, window, vid, 'augmented')
            original = model.predict_prepared(inputs, parent_rows, parent_windows)
            unions = {CONTROL: original['events']}
            for arm, (late, binary) in ARMS.items():
                unions[arm], receipt = decode(inputs[0], parent_rows, parent_windows,
                    original['probabilities'], original['presence'], original['location_logits'],
                    late=late, binary=binary, separation=model.minimum_separation_seconds)
                receipts.append(dict(video_id=vid, arm=arm, **receipt))
            for arm, events in unions.items():
                added = gap.apply(videos[vid], observations[vid], events)
                final, _ = table(added['events'], priors[vid], config)
                arms[arm].append(dict(video_id=vid, events=final))
            if adapt.identity(arms[CONTROL][-1]['events']) != adapt.identity(reference[vid]):
                raise ValueError('Baseline output mismatch: ' + vid)
        print('Completed source fold', fid, flush=True)
    hashes = {}
    for arm, rows in arms.items():
        (output / arm).mkdir()
        fixed.write_predictions(output / arm, rows)
        hashes[arm] = fixed.sha(output / arm / 'predictions_by_video.json')
    fixed.write(output / 'prediction_seal.json', dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
        predictions=hashes, source_sha256=digests, baseline_frame_pts_xy_exact=True))
    fixed.write(output / 'nomination_receipts.json', receipts)
    timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
    scorer = h.load_module('sprint_temporal_scorer', h.SCORER)
    summary = dict(videos=121, baseline_frame_pts_xy_exact=True, comparisons={})
    for name, tolerance in (('strict', 0.), ('40ms', .04)):
        results = {arm: score(scorer, timeline, rows, tolerance) for arm, rows in arms.items()}
        for arm, value in results.items():
            fixed.write(output / arm / (name + '.json'), value)
        if name == 'strict' and adapt.compact(results[CONTROL]) != adapt.compact(fixed.read(ref / 'strict.json')):
            raise ValueError('Baseline score mismatch')
        differences = {arm: h.outcome_difference(results[CONTROL], results[arm]) for arm in ARMS}
        fixed.write(output / (name + '_differences.json'), differences)
        summary['comparisons'][name] = dict(arms={a: adapt.compact(v) for a, v in results.items()},
            pairs={a: dict(recovered=len(d['recovered_event_ids']), lost=len(d['lost_event_ids']),
                          new_fp=len(d['new_fp_predictions']), removed_fp=len(d['removed_fp_predictions']))
                   for a, d in differences.items()})
        print(name, {a: adapt.compact(v)['metrics'] for a, v in results.items()}, flush=True)
    fixed.write(output / 'summary.json', summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), completed=False,
                  command=sys.argv, training_runs=0, protected33_used=False, public15_used=False, external130_used=False)
    start = time.perf_counter()
    fixed.write(args.output / 'run_status.json', status)
    try:
        run(args.output)
        status.update(completed=True, exit_code=0)
    except Exception:
        status.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter() - start)
        fixed.write(args.output / 'run_status.json', status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n')
