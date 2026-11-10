"""Seal a fixed visual-shortlist pair before strict and 40 ms temporal scoring."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
EXPERIMENTS = EXP.parent
sys.path.insert(0, str(EXPERIMENTS / '20261109_hierarchical_contact/code'))
from replay_hierarchy import adapt, fixed, score
sys.path.insert(0, str(EXPERIMENTS / '20261109_contact_visual_evidence/code'))
from replay_visual_pair import dense_with_visual

CONTROL = 'CHANNEL_CONTROL'
CANDIDATE = 'ADAPTED_VISUAL'


def run(args):
    import torch
    torch.set_num_threads(1)
    allowed, videos, folds, priors, table_config, table_select, digests = fixed.load_fixed_inputs()
    runtime = EXPERIMENTS / ('20261108_branch_consolidation/runs/packet_v001/bundle/version/'
                            'participant/pingpang')
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.event_decision_v001.selection import select_events
    from participant.event_union_v001.runtime import combine_events
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime

    old_visual = EXPERIMENTS / '20261109_contact_visual_evidence'
    shortlist_path = old_visual / 'versions/v001/participant/pingpang/participant/contact_visual_v001/shortlist.py'
    shortlist_ids = fixed.h.load_module('frozen_visual_shortlist', shortlist_path).shortlist_ids
    floor = fixed.read(old_visual / 'protocol_v001.json')['fusion']['minimum_probability']
    for path in (Path(__file__), EXP / 'protocol_v001.json', shortlist_path,
                 old_visual / 'protocol_v001.json', old_visual / 'code/replay_visual_pair.py'):
        fixed.tracked(path, digests)
    ref = fixed.TABLE_RUN / 'LOFO/CHANNEL'
    table_seal = fixed.read(fixed.TABLE_RUN / 'prediction_seal.json')
    fixed.tracked(ref / 'predictions_by_video.json', digests,
                  table_seal['prediction_sha256']['LOFO/CHANNEL'])
    reference = {r['video_id']: r['events'] for r in fixed.read(ref / 'predictions_by_video.json')}
    visual = None
    if args.visual_probabilities:
        receipt_path = args.visual_probabilities.parent / 'run_status.json'
        receipt = fixed.read(receipt_path)
        fixed.require(receipt['completed'] and receipt['training_runs'] == len(folds)
                      and not any(receipt[key] for key in ('public15_used', 'protected33_used', 'external130_used')),
                      'Expected completed development121-only source-held-out fit')
        fixed.tracked(receipt_path, digests)
        fixed.tracked(args.visual_probabilities, digests, receipt['predictions_sha256'])
        visual = fixed.read(args.visual_probabilities)
        fixed.require(set(visual) == allowed and sum(map(len, visual.values())) == receipt['candidates'],
                      'Visual probability membership differs from development121')
    dataset = adapt.EXP / 'runs/dataset_v002'
    dense, window = (adapt.load_dataset(dataset / kind) for kind in ('dense', 'window'))
    for kind in ('dense', 'window'):
        for name in ('features.npz', 'index.jsonl', 'windows.json'):
            fixed.tracked(dataset / kind / name, digests)
    weights_path = adapt.EXP / 'runs/evaluation_v001/prediction_seal.json'
    fixed.tracked(weights_path, digests)
    weights = fixed.read(weights_path)['weights_sha256']
    h = fixed.h
    observations = h.grouped_jsonl(h.RESERVOIR / 'runtime/observations.jsonl', allowed)
    predictions = {CONTROL: []}
    if visual is not None:
        predictions[CANDIDATE] = []
    support = []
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
        separation = model.minimum_separation_seconds
        for vid in sorted(fold['held_out_video_ids']):
            inputs, parent_rows, parent_windows = adapt.prepare_inputs(dense, window, vid, 'augmented')
            original = model.predict_prepared(inputs, parent_rows, parent_windows)
            pool = inputs[0]
            union = {CONTROL: original['events']}
            dense_events = {CONTROL: original['dense_events']}
            if visual is not None:
                fixed.require(set(visual[vid]) == {row['candidate_id'] for row in pool},
                              'Visual IDs differ from frozen candidate pool: '+vid)
                keys = shortlist_ids(pool, original['probabilities'], original['dense_events'],
                                     original['window_events'], separation, include_boundary=False)
                selected = {key: visual[vid][key] for key in keys}
                probabilities, count = dense_with_visual(pool, original['probabilities'], selected, floor)
                dense_events[CANDIDATE] = select_events(pool, probabilities,
                    minimum_separation_seconds=separation)
                union[CANDIDATE] = combine_events(dense_events[CANDIDATE], original['window_events'],
                    minimum_separation_seconds=separation)
            gap_events = {}
            for arm in predictions:
                gap_events[arm] = gap.apply(videos[vid], observations[vid], union[arm])['events']
                final, _ = table_select(gap_events[arm], priors[vid], table_config)
                predictions[arm].append(dict(video_id=vid, events=final))
            fixed.require(adapt.identity(predictions[CONTROL][-1]['events']) == adapt.identity(reference[vid]),
                          'Frozen CHANNEL frame/PTS/XY differs: '+vid)
            if visual is not None:
                support.append(dict(video_id=vid, candidates=len(pool), applied=count,
                    dense_changed=adapt.identity(dense_events[CONTROL]) != adapt.identity(dense_events[CANDIDATE]),
                    union_changed=adapt.identity(union[CONTROL]) != adapt.identity(union[CANDIDATE]),
                    gap_changed=adapt.identity(gap_events[CONTROL]) != adapt.identity(gap_events[CANDIDATE]),
                    final_changed=adapt.identity(predictions[CONTROL][-1]['events']) != adapt.identity(predictions[CANDIDATE][-1]['events'])))
        print(f'fold {fid:02d}: frozen CHANNEL control exact', flush=True)
    hashes = {}
    for arm, rows in predictions.items():
        (args.output / arm).mkdir()
        fixed.write_predictions(args.output / arm, rows)
        hashes[arm] = fixed.sha(args.output / arm / 'predictions_by_video.json')
    fixed.write(args.output / 'prediction_seal.json', dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
        prediction_sha256=hashes, input_sha256=digests))
    fixed.write(args.output / 'support.json', support)
    summary = dict(control_frame_pts_xy_exact=True, videos=len(allowed), source_groups=len(folds),
                   shortlist='strict conflict boundary, frozen original rule', comparisons={},
                   complete_video_fps_measured=False, training_runs=0)
    if visual is not None:
        # Every paired prediction is saved and hashed before labels are read for scoring.
        timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
        scorer = h.load_module('adapted_visual_temporal_scorer', h.SCORER)
        for metric, tolerance in (('strict', 0.), ('40ms', .04)):
            scores = {arm: score(scorer, timeline, rows, tolerance) for arm, rows in predictions.items()}
            for arm, result in scores.items():
                fixed.write(args.output / arm / f'{metric}.json', result)
            summary['comparisons'][metric] = dict(before=adapt.compact(scores[CONTROL]),
                after=adapt.compact(scores[CANDIDATE]), difference=adapt.difference(scores[CONTROL], scores[CANDIDATE]))
            if metric == 'strict':
                fixed.require(adapt.compact(scores[CONTROL]) == adapt.compact(fixed.read(ref / 'strict.json')),
                              'Frozen CHANNEL strict score differs')
        summary['visual_scores_sha256'] = fixed.sha(args.visual_probabilities)
        summary['applied_candidates'] = sum(row['applied'] for row in support)
    fixed.write(args.output / 'summary.json', summary)
    print(dict(control_exact=True, arms=list(predictions), scored=visual is not None), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--visual-probabilities', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if args.visual_probabilities:
        args.visual_probabilities = args.visual_probabilities.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    receipt = dict(completed=False, command=sys.argv, started_utc=datetime.now(timezone.utc).isoformat(),
                   public15_used=False, protected33_used=False, external130_used=False)
    try:
        run(args)
        receipt.update(completed=True, exit_code=0)
    except BaseException:
        receipt.update(exit_code=1, error=traceback.format_exc())
        raise
    finally:
        receipt.update(wall_seconds=time.perf_counter()-started, ended_utc=datetime.now(timezone.utc).isoformat())
        fixed.write(args.output / 'run_status.json', receipt)
        (args.output / 'exit_code.txt').write_text(str(receipt['exit_code'])+'\n', encoding='ascii')


if __name__ == '__main__':
    main()
