"""Reproduce original121 CHANNEL, seal a fixed selector arm, then score."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/20261109_hierarchical_contact/code'))
from replay_hierarchy import adapt, fixed, score
from selector import select_window_events, semantic_checks

CONTROL = 'CHANNEL_TABLE'
CANDIDATE = 'TOLERANCE_LOCATION'


def event_changes(before, after):
    old, new = {r['frame_id']: r for r in before}, {r['frame_id']: r for r in after}
    shared = old.keys() & new.keys()
    return dict(before=len(before), after=len(after),
        removed_frames=sorted(old.keys() - new.keys()), added_frames=sorted(new.keys() - old.keys()),
        same_frame_xy_changes=[f for f in sorted(shared) if (old[f]['x'], old[f]['y']) != (new[f]['x'], new[f]['y'])])


def run(output):
    import torch
    torch.set_num_threads(1)
    allowed, videos, folds, priors, config, table, digests = fixed.load_fixed_inputs()
    runtime = ROOT / 'experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant/pingpang'
    sys.path.insert(0, str(runtime))
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.masked_gap_v001.runtime import Runtime as GapRuntime
    from participant.event_union_v001.runtime import combine_events
    from participant.event_window_v001.selection import select_window_events as original_selector
    from participant.event_decision_v001.selection import select_events

    protocol = fixed.read(EXP / 'protocol_v001.json')
    if protocol['rule']['posterior'] != "softmax of location_logits[:,0] over each existing window's member rows, exactly the support of the trained location loss":
        raise ValueError('Frozen protocol unexpectedly changed')
    for path in [EXP / 'protocol_v001.json', Path(__file__), EXP / 'code/selector.py',
                 ROOT / 'experiments/20261110_sprint_decoding/code/replay.py',
                 adapt.EXP / 'code/train_adapted.py', Path(adapt.__file__), Path(fixed.__file__)]:
        fixed.tracked(path, digests)
    for relative in ['channel_adaptation_v001/runtime.py', 'channel_adaptation_v001/inputs.py',
                     'event_window_v001/selection.py', 'event_decision_v001/selection.py',
                     'event_union_v001/runtime.py', 'masked_gap_v001/runtime.py']:
        fixed.tracked(runtime / 'participant' / relative, digests)
    checks = semantic_checks()
    fixed.write(output / 'semantic_checks.json', checks)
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
    arms, receipts = {CONTROL: [], CANDIDATE: []}, []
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
            if vid not in allowed:
                raise ValueError('Non-development video')
            inputs, parent_rows, parent_windows = adapt.prepare_inputs(dense, window, vid, 'augmented')
            original = model.predict_prepared(inputs, parent_rows, parent_windows)
            parent_pool = [inputs[0][i] for i in parent_rows]
            raw_args = (parent_pool, parent_windows, original['presence'], original['location_logits'])
            reproduction, _ = select_window_events(*raw_args,
                minimum_separation_seconds=model.minimum_separation_seconds, use_tolerance=False)
            actual = original_selector(*raw_args, minimum_separation_seconds=model.minimum_separation_seconds)
            if reproduction != actual or reproduction != original['window_events']:
                raise ValueError('Original window selector reproduction mismatch: ' + vid)
            dense_again = select_events(inputs[0], original['probabilities'],
                minimum_separation_seconds=model.minimum_separation_seconds)
            if dense_again != original['dense_events']:
                raise ValueError('Dense selector mismatch: ' + vid)
            changed_windows, receipt = select_window_events(*raw_args,
                minimum_separation_seconds=model.minimum_separation_seconds)
            candidate_union = combine_events(original['dense_events'], changed_windows,
                minimum_separation_seconds=model.minimum_separation_seconds)
            unions = {CONTROL: original['events'], CANDIDATE: candidate_union}
            for arm, events in unions.items():
                added = gap.apply(videos[vid], observations[vid], events)
                final, _ = table(added['events'], priors[vid], config)
                arms[arm].append(dict(video_id=vid, events=final))
            if adapt.identity(arms[CONTROL][-1]['events']) != adapt.identity(reference[vid]):
                raise ValueError('Baseline output mismatch: ' + vid)
            receipts.append(dict(video_id=vid, fold=fid, **receipt,
                window_output=event_changes(original['window_events'], changed_windows),
                union_output=event_changes(original['events'], candidate_union),
                final_output=event_changes(arms[CONTROL][-1]['events'], arms[CANDIDATE][-1]['events'])))
        print('Completed source fold', fid, flush=True)
    hashes = {}
    for arm, rows in arms.items():
        if {row['video_id'] for row in rows} != allowed or len(rows) != 121:
            raise ValueError('Prediction whitelist mismatch')
        (output / arm).mkdir()
        fixed.write_predictions(output / arm, rows)
        hashes[arm] = fixed.sha(output / arm / 'predictions_by_video.json')
    fixed.write(output / 'nomination_receipts.json', receipts)
    fixed.write(output / 'prediction_seal.json', dict(sealed_utc=datetime.now(timezone.utc).isoformat(),
        predictions=hashes, source_sha256=digests, baseline_frame_pts_xy_exact=True,
        original_window_selector_all_fields_exact=True, dense_events_all_fields_exact=True))
    timeline = fixed.read(h.RESERVOIR / 'training/timeline.json')
    scorer = h.load_module('tolerance_location_scorer', h.SCORER)
    changed = [c for r in receipts for c in r['changes']]
    summary = dict(videos=121, baseline_frame_pts_xy_exact=True,
        original_window_selector_all_fields_exact=True, semantic_checks=checks,
        location_supervision=dict(source='experiments/20261108_channel_event_adaptation/code/train_adapted.py',
            lines=[224, 237], objective='logsumexp(all valid member logits) - logsumexp(positive member logits)',
            class_zero='table_contact', calibrated_probability_claim=False),
        window_changes=dict(total_windows=sum(r['windows'] for r in receipts),
            presence_passed=sum(r['presence_passed'] for r in receipts), changed_winners=len(changed),
            changed_videos=sum(r['changed_window_winners'] > 0 for r in receipts),
            frame_shift_counts=dict(Counter(c['chosen_frame'] - c['original_frame'] for c in changed))),
        output_changes={stage:dict(
            changed_videos=sum(bool(r[stage]['removed_frames'] or r[stage]['added_frames'] or r[stage]['same_frame_xy_changes']) for r in receipts),
            removed_frames=sum(len(r[stage]['removed_frames']) for r in receipts),
            added_frames=sum(len(r[stage]['added_frames']) for r in receipts),
            same_frame_xy_changes=sum(len(r[stage]['same_frame_xy_changes']) for r in receipts))
            for stage in ('window_output', 'union_output', 'final_output')},
        comparisons={}, training_runs=0, protected33_used=False, public15_used=False, external130_used=False,
        scope='Repeated development121 source-held-out strict/40ms time-only evaluation; not official XY score or full FPS')
    for name, tolerance in (('strict', 0.), ('40ms', .04)):
        results = {arm: score(scorer, timeline, rows, tolerance) for arm, rows in arms.items()}
        for arm, value in results.items():
            fixed.write(output / arm / (name + '.json'), value)
        if name == 'strict' and adapt.compact(results[CONTROL]) != adapt.compact(fixed.read(ref / 'strict.json')):
            raise ValueError('Baseline score mismatch')
        difference = h.outcome_difference(results[CONTROL], results[CANDIDATE])
        fixed.write(output / (name + '_differences.json'), difference)
        base_sources = {r['camera_family']: r for r in results[CONTROL]['per_camera_family']}
        source_delta = [dict(camera_family=r['camera_family'],
            delta={k:r[k]-base_sources[r['camera_family']][k] for k in ('tp', 'fp', 'fn', 'f1')})
            for r in results[CANDIDATE]['per_camera_family']]
        summary['comparisons'][name] = dict(arms={a: adapt.compact(v) for a, v in results.items()},
            pairs=dict(recovered=len(difference['recovered_event_ids']), lost=len(difference['lost_event_ids']),
                       new_fp=len(difference['new_fp_predictions']), removed_fp=len(difference['removed_fp_predictions'])),
            source_deltas=source_delta)
        print(name, {a: adapt.compact(v)['metrics'] for a, v in results.items()}, flush=True)
    fixed.write(output / 'summary.json', summary)
    analysis = EXP / 'analysis/result_v001.json'
    if analysis.exists():
        raise ValueError('Refuse to overwrite prior summary')
    fixed.write(analysis, dict(summary, prediction_seal_sha256=fixed.sha(output / 'prediction_seal.json'),
        summary_path=h.relative(output / 'summary.json'), summary_sha256=fixed.sha(output / 'summary.json')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if not args.output.is_relative_to(EXP / 'runs'):
        raise ValueError('Output must stay within this experiment runs directory')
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
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(), seconds=time.perf_counter()-start)
        fixed.write(args.output / 'run_status.json', status)
        (args.output / 'exit_code.txt').write_text(str(status['exit_code']) + '\n')
