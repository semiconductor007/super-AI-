"""Single fixed development121 test of CHANNEL plus the existing geometry head."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT / 'experiments/20261107_geometry_decision_rethink'
GEO = OLD / 'runs/geometry_prototype_v002'
TABLE = ROOT / 'experiments/20261108_table_prior_potential/runs/table_prediction_evaluation_v001'
NOMINATIONS = ROOT / 'experiments/20261106_streaming_3d_restore/runs/cached_fusion_v002/3d_nominations.json'
INVENTORY = OLD / 'runs/geometry_inventory_v001/all_inferred_windows.jsonl'
MODEL = OLD / 'versions/v001/participant/pingpang/participant/geometry_decision_v001/model.py'
sys.path.insert(0, str(ROOT / 'experiments/20261109_trajectory_attribution/code'))
import replay_masked_table as fixed


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def lines(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def identity(event):
    return tuple(event[k] for k in ('frame_id', 'pts_seconds', 'x', 'y'))


def sources():
    paths = [Path(__file__), MODEL, NOMINATIONS, INVENTORY, OLD / 'protocol_v002.json',
             GEO / 'oof_geometry_probabilities.npy', GEO / 'report.json', GEO / 'predictions.json',
             TABLE / 'LOFO/CHANNEL/predictions_by_video.json', TABLE / 'LOFO/CHANNEL/strict.json',
             TABLE / 'prediction_seal.json',
             ROOT / 'experiments/20261105_coverage_aware_events/runs/combined_runtime_v001/predictions.jsonl']
    paths += sorted((GEO / 'folds').glob('*/weights.json'))
    paths += sorted((GEO / 'folds').glob('*/membership.json'))
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in paths}


def freeze():
    allowed, _, _, _, config, _, digests = fixed.load_fixed_inputs()
    plan = dict(
        schema='sprint.geometry141.channel_fixed.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        task='/root/sprint_geometry', videos=sorted(allowed),
        question='Can the frozen 141-parameter geometry nominations add net value to current CHANNEL_TABLE?',
        arms=['CHANNEL_TABLE', 'CHANNEL_TABLE_GEOMETRY141'],
        geometry='Original native-observation geometry cache and existing per-source 141-parameter heads; no new fit',
        admission='p(table) strictly greater than p(racket) and p(background), identical to old head',
        conflict=dict(primary='Preserve every current final 2D output with its original time and XY',
                      additional='Descending log p(table)/max(p(racket),p(background)); earlier PTS breaks ties',
                      minimum_separation_seconds=0.08,
                      geometry_vs_2d='Reject any additional nomination within 80 ms of an existing 2D output',
                      geometry_vs_geometry='Greedy old margin ordering, same 80 ms separation',
                      final_table='Apply the exact existing source-held-out table gate after combining'),
        difference_from_old141='Old choose prioritized accepted 3D over 2D; this additive experiment preserves current 2D priority explicitly.',
        table_config=config.__dict__,
        metric='Strict interval time F1 primary; unchanged 40 ms time F1 secondary; per-source and event delta',
        advance='Need a useful net gain over current CHANNEL before any deployment or full-video GPU work; no threshold search',
        constraints=dict(training_runs=0, public15_used=False, protected33_used=False, external130_used=False,
                         ssh=False, full_video_inference=False, coordinate_truth_score=False),
        input_sha256={**digests, **sources()})
    save(EXP / 'protocol_v001.json', plan)
    print(json.dumps(dict(frozen=True, protocol_sha256=sha(EXP / 'protocol_v001.json'))))


def load_geometry(allowed, folds):
    spec = importlib.util.spec_from_file_location('fixed_geometry141', MODEL)
    model = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(model)
    rows = lines(INVENTORY)
    assert len(rows) == 7574 and {r['video_id'] for r in rows} <= allowed
    raw = model.matrix(rows)
    probabilities = np.load(GEO / 'oof_geometry_probabilities.npy')
    assert probabilities.shape == (7574, 3)
    checked = set()
    max_error = 0.0
    for fold in folds:
        held = [i for i, r in enumerate(rows) if r['video_id'] in fold['held_out_video_ids']]
        if not held:
            continue
        directory = GEO / 'folds' / str(fold['fold_id'])
        membership, weights = read(directory / 'membership.json'), read(directory / 'weights.json')
        assert held == membership['held_rows']
        assert not set(held) & set(membership['legal_rows'])
        assert all(rows[i]['video_id'] in fold['train_video_ids'] for i in membership['legal_rows'])
        error = float(np.abs(model.probabilities(raw[held], weights) - probabilities[held]).max())
        assert error < 2e-6
        max_error = max(max_error, error)
        checked.update(held)
    assert checked == set(range(len(rows)))
    by_video = {v: {} for v in allowed}
    for row, p in zip(rows, probabilities):
        by_video[row['video_id']][row['native_frame_id']] = p
    nominations = {v: [] for v in allowed}
    for event in read(NOMINATIONS):
        assert event['video_id'] in allowed
        nominations[event['video_id']].append(event)
    assert sum(map(len, nominations.values())) == 360
    # Reproduce the old decision output exactly before evaluating a new combination.
    branches = {r['video_id']: r for r in lines(ROOT / 'experiments/20261105_coverage_aware_events/runs/combined_runtime_v001/predictions.jsonl')}
    old = {v: [] for v in allowed}
    for r in read(GEO / 'predictions.json'):
        old[r['clip_id']].append(r)
    for vid in sorted(allowed):
        events, _ = model.choose(branches[vid], nominations[vid], by_video[vid])
        assert [identity(e) for e in events] == [identity(e) for e in old[vid]]
    return nominations, by_video, dict(old141_exact_prediction_reproduction=True, linear_max_probability_error=max_error)


def combine(two_d, nominations, scores, separation):
    admitted = []
    rejected_class = []
    for nomination in nominations:
        p = scores[nomination['frame_id']]
        if p[0] <= max(p[1:]):
            rejected_class.append(nomination['frame_id'])
            continue
        margin = float(np.log(max(p[0], 1e-30)) - np.log(max(p[1], p[2], 1e-30)))
        admitted.append(((-margin, nomination['pts_seconds'], nomination['frame_id']), nomination, p))
    selected = list(two_d)
    blocked_existing, blocked_new, added = [], [], []
    for _, nomination, p in sorted(admitted, key=lambda t: t[0]):
        if any(abs(nomination['pts_seconds'] - e['pts_seconds']) < separation - 1e-12 for e in two_d):
            blocked_existing.append(nomination['frame_id'])
            continue
        if any(abs(nomination['pts_seconds'] - e['pts_seconds']) < separation - 1e-12 for e in selected[len(two_d):]):
            blocked_new.append(nomination['frame_id'])
            continue
        event = dict(nomination, geometry141_probabilities=p.tolist(), selected_model='geometry141_additive')
        selected.append(event)
        added.append(nomination['frame_id'])
    return sorted(selected, key=lambda e: (e['pts_seconds'], e['frame_id'])), dict(
        nominations=len(nominations), class_admitted=len(admitted), rejected_class=rejected_class,
        blocked_by_2d=blocked_existing, blocked_by_new_geometry=blocked_new, added_before_table=added)


def score(scorer, timeline, rows, tolerance):
    predictions = [dict(event, clip_id=row['video_id'], native_frame_id=event['frame_id'])
                   for row in rows for event in row['events']]
    return scorer.evaluate(timeline, predictions, tolerance)


def execute(out):
    plan = read(EXP / 'protocol_v001.json')
    for path, expected in plan['input_sha256'].items():
        assert sha(ROOT / path) == expected, path
    allowed, _, folds, priors, config, table, _ = fixed.load_fixed_inputs()
    assert sorted(allowed) == plan['videos'] and config.__dict__ == plan['table_config']
    nominations, scores, checks = load_geometry(allowed, folds)
    ref_path = TABLE / 'LOFO/CHANNEL/predictions_by_video.json'
    assert sha(ref_path) == read(TABLE / 'prediction_seal.json')['prediction_sha256']['LOFO/CHANNEL']
    original = read(ref_path)
    assert {r['video_id'] for r in original} == allowed
    variant, receipts = [], []
    baseline_count, added_count, removed_table = 0, 0, 0
    for row in original:
        vid, events = row['video_id'], row['events']
        # Verify the current table gate is idempotent for the frozen main output.
        same, _ = table(events, priors[vid], config)
        assert [identity(e) for e in same] == [identity(e) for e in events]
        merged, receipt = combine(events, nominations[vid], scores[vid], plan['conflict']['minimum_separation_seconds'])
        final, table_receipt = table(merged, priors[vid], config)
        assert {identity(e) for e in events} <= {identity(e) for e in final}
        final_added = [e for e in final if identity(e) not in {identity(o) for o in events}]
        baseline_count += len(events)
        added_count += len(final_added)
        removed_table += len(merged) - len(final)
        variant.append(dict(video_id=vid, events=final))
        receipts.append(dict(video_id=vid, **receipt, table=table_receipt, added_final=[e['frame_id'] for e in final_added]))
    arms = dict(CHANNEL_TABLE=original, CHANNEL_TABLE_GEOMETRY141=variant)
    for arm, rows in arms.items():
        save(out / arm / 'predictions_by_video.json', rows)
    save(out / 'receipts.json', receipts)
    seal = dict(created_utc=datetime.now(timezone.utc).isoformat(), protocol_sha256=sha(EXP / 'protocol_v001.json'),
                predictions={arm: sha(out / arm / 'predictions_by_video.json') for arm in arms})
    save(out / 'prediction_seal.json', seal)
    # Labels are loaded only after both prediction arms are sealed.
    timeline = fixed.read(fixed.h.RESERVOIR / 'training/timeline.json')
    scorer = fixed.h.load_module('sprint_geo_timeline', fixed.h.SCORER)
    results = {}
    for arm, rows in arms.items():
        results[arm] = {}
        for label, tolerance in [('strict', 0.0), ('40ms', 0.04)]:
            result = score(scorer, timeline, rows, tolerance)
            assert result['eligible_positive_events'] == 680
            save(out / arm / (label + '.json'), result)
            results[arm][label] = result
    baseline = results['CHANNEL_TABLE']['strict']
    existing = read(TABLE / 'LOFO/CHANNEL/strict.json')
    assert baseline['metrics_on_evaluable_regions'] == existing['metrics_on_evaluable_regions']
    assert baseline['matching']['pairs'] == existing['matching']['pairs']
    comparisons = {}
    for label in ['strict', '40ms']:
        a, b = (results[k][label] for k in arms)
        ah, bh = ({p['event_id'] for p in r['matching']['pairs']} for r in (a, b))
        family = {k: {r['camera_family']: r for r in results[k][label]['per_camera_family']} for k in arms}
        old_family, new_family = family.values()
        comparisons[label] = dict(
            baseline=a['metrics_on_evaluable_regions'], candidate=b['metrics_on_evaluable_regions'],
            recovered_event_ids=sorted(bh-ah), lost_event_ids=sorted(ah-bh),
            per_source=[dict(source=f, delta_tp=new_family[f]['tp']-old_family[f]['tp'],
                             delta_fp=new_family[f]['fp']-old_family[f]['fp'],
                             delta_f1=new_family[f]['f1']-old_family[f]['f1']) for f in sorted(old_family)])
    result = dict(completed=True, protocol_sha256=seal['protocol_sha256'],
                  prediction_seal_sha256=sha(out / 'prediction_seal.json'),
                  checks=dict(**checks, channel_existing_scoring_reproduced=True, original_outputs_all_preserved=True),
                  counts=dict(videos=121, original_outputs=baseline_count, geometry_nominations=360,
                              class_admitted=sum(r['class_admitted'] for r in receipts),
                              blocked_by_2d=sum(len(r['blocked_by_2d']) for r in receipts),
                              blocked_by_new_geometry=sum(len(r['blocked_by_new_geometry']) for r in receipts),
                              table_removed_geometry=removed_table, final_added=added_count),
                  comparisons=comparisons,
                  training_runs=0, pretrained_model_forwards=0, full_video_inference=0,
                  geometry_linear_reproduction=True, public15_used=False, protected33_used=False, external130_used=False,
                  full_inference_fps=None,
                  limits=['Geometry uses original native observations, current CHANNEL uses its frozen adapted path.',
                          'No new coordinate truth or full-video speed evaluation.',
                          'Repeated source-held-out development evaluation; no independent-generalization claim.'])
    save(out / 'report.json', result)
    save(EXP / 'analysis/result_v001.json', result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze', action='store_true')
    args = parser.parse_args()
    if args.freeze:
        freeze()
        return
    out = EXP / 'runs/replay_v001'
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    status = dict(task='/root/sprint_geometry', started_utc=datetime.now(timezone.utc).isoformat(),
                  command=sys.argv, completed=False, exit_code=1)
    try:
        report = execute(out)
        status.update(completed=True, exit_code=0)
        print(json.dumps(dict(counts=report['counts'], comparisons=report['comparisons']), ensure_ascii=False))
    except BaseException:
        (out / 'error.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-start)
        save(out / 'run_status.json', status)
        (out / 'exit_code.txt').write_text(str(status['exit_code'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
