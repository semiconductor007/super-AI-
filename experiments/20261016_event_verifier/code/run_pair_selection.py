"""Run one frozen selector, seal predictions, then evaluate development labels."""
import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from common import EXP, TASK, read, dump, sha, now, check_lock


def checks(choose, cfg):
    def row(f, score, stages):
        return dict(candidate=dict(frame_id=f, x=float(f), y=300., stages=stages),
                    conditional_landing_score=score)
    context = [dict(observed=True, turn_known=True) for _ in range(100)]
    old = row(40, .01, ['final'])
    valid_stage = cfg.get('eligible_source_stages', cfg.get('eligible_alternative_stages'))[0]
    new = row(44, .99, [valid_stage])
    cases = [([old, new], 1),
             ([row(5, .01, ['final']), row(9, .99, [valid_stage])], 0),
             ([old, new, row(46, .99, [valid_stage])], 0),
             ([old, row(44, .99, ['ineligible_source'])], 0),
             ([old, new, row(50, .6, ['final'])], 0)]
    for rows, expected in cases:
        frozen = json.dumps(rows, sort_keys=True)
        geometry = {(r['candidate']['frame_id'], r['candidate']['x'], r['candidate']['y']): True for r in rows}
        result, decisions, _ = choose(rows, context, 100, cfg, geometry)
        assert len(decisions) == expected
        assert len(result) == sum('final' in r['candidate']['stages'] for r in rows)
        assert json.dumps(rows, sort_keys=True) == frozen
    return dict(cases=5, scope='Pair success, clip-boundary abstention, ambiguity, geometry and neighbour conflict')


def coverage(events, predictions):
    landings = [e for e in events if e['kind'] == 'landing']
    hits = [e for e in events if e['kind'] == 'racket_hit']
    frames = [p['frame_id'] for p in predictions]
    edges = [[i for i, f in enumerate(frames) if f in e['frames']] for e in landings]
    occupied = {}

    def augment(k, seen):
        for i in edges[k]:
            if i in seen:
                continue
            seen.add(i)
            if i not in occupied or augment(occupied[i], seen):
                occupied[i] = k
                return True
        return False

    for k in range(len(landings)):
        augment(k, set())
    categories = Counter()
    for f in frames:
        bounce = any(f in e['frames'] for e in landings)
        hit = any(f in e['frames'] for e in hits)
        categories['both_intervals' if hit and bounce else 'landing_only_interval' if bounce
                   else 'hit_only_interval' if hit else 'unlabelled_or_excluded'] += 1
    return dict(eligible_landings=len(landings), one_to_one_covered_landings=len(occupied),
                individually_covered_ids=[e['event_id'] for e, edge in zip(landings, edges) if edge],
                categories=dict(categories))


def main():
    import numpy as np
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='pair_selection_v001')
    parser.add_argument('--protocol', default='pair_selection_protocol_v001.json')
    args = parser.parse_args()
    if '/' in args.run or '\\' in args.run or args.run in ('.', '..'):
        raise ValueError('Invalid run identifier')
    check_lock()
    if '/' in args.protocol or '\\' in args.protocol:
        raise ValueError('Invalid protocol identifier')
    protocol_path = EXP / 'analysis' / args.protocol
    protocol = read(protocol_path)
    module_path = EXP / protocol.get('module_relative_path', 'versions/selection_v001/participant/pingpang/participant/event_selection_v001/selection.py')
    assert sha(module_path) == protocol['module_sha256']
    module_spec = importlib.util.spec_from_file_location('frozen_pair_selector', module_path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    def choose(rows, context, frames, config, geometry):
        if protocol.get('version', 1) == 2:
            return module.choose(rows, context, frames, config, geometry)
        return module.choose(rows, context, frames, config)
    guard_checks = checks(choose, protocol['config'])
    geometry_bysegment = defaultdict(dict)
    if protocol.get('version', 1) == 2:
        support_path = EXP / 'analysis/pair_support_v001.json'
        assert sha(support_path) == protocol['support_sha256']
        for pair in read(support_path)['pairs']:
            point = pair['new']['event']
            key = (point['frame_id'], point['x'], point['y'])
            values = geometry_bysegment[pair['segment_id']]
            value = pair['new']['e06_spatial_keep']
            assert key not in values or values[key] == value
            values[key] = value
        # Missing or negative actual geometry must abstain, even with high class scores.
        context = [dict(observed=True, turn_known=True) for _ in range(100)]
        rows = [dict(candidate=dict(frame_id=f, x=float(f), y=300., stages=stages), conditional_landing_score=score)
                for f, score, stages in [(40, .01, ['final']), (44, .99, ['e03'])]]
        assert not choose(rows, context, 100, protocol['config'], {})[1]
        guard_checks['actual_geometry_missing_abstention'] = True
    out = EXP / 'runs' / args.run
    out.mkdir(exist_ok=False)
    state = dict(status='running', started_at=now(), stage='label_free_selection')
    dump(out / 'run_status.json', state)
    try:
        source = EXP / 'runs/candidate_coordinate_wiring_v001/scored_coordinate_candidates.jsonl'
        assert sha(source) == protocol['input_stream_sha256']
        cache = EXP / 'runs/pilot_v001_features'
        assert sha(cache / 'index.json') == protocol['cache_index_sha256']
        index = read(cache / 'index.json')
        split = read(EXP / 'analysis/split.json')
        assert sha(EXP / 'analysis/split.json') == protocol['split_sha256']
        candidates = defaultdict(list)
        for line in source.read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            candidates[row['segment_id']].append(row)
        entries = [r for r in index['segments'] if r['video_id'] in split['development']]
        segment_ids = {r['segment_id'] for r in entries}
        manifest = read(EXP / 'analysis/development_books_v001/manifest.json')
        assert segment_ids == set(manifest['records'])
        # Empty ledgers are valid: retain difficult clips with zero candidates.
        assert set(candidates) == {s for s, r in manifest['records'].items() if r['hypotheses']}
        parent_stream = cache / 'predictions.jsonl'
        parents = defaultdict(list)
        for line in parent_stream.read_text(encoding='utf8').splitlines():
            row = json.loads(line)
            if row['video_id'] in segment_ids:
                parents[row['video_id']].append(row)
        predictions = []
        changes = []
        gates = Counter()
        loaded = []
        feature_names = index['features']
        for r in entries:
            path = cache / r['path']
            assert sha(path) == r['sha256']
            with np.load(path, allow_pickle=False) as z:
                x = z['features'].copy()
            context = [dict(observed=bool(f[feature_names.index('observed')]),
                            turn_known=bool(f[feature_names.index('turn_known')])) for f in x]
            chosen, decisions, counts = choose(candidates[r['segment_id']], context, r['frames'],
                                               protocol['config'], geometry_bysegment[r['segment_id']])
            loaded.append(r['segment_id'])
            gates.update(counts)
            original = parents[r['segment_id']]
            parent_ids = {(p['frame_id'], p['x'], p['y']) for p in original}
            ledger_parents = {(p['candidate']['frame_id'], p['candidate']['x'], p['candidate']['y'])
                              for p in candidates[r['segment_id']] if 'final' in p['candidate']['stages']}
            assert parent_ids == ledger_parents
            if not decisions:
                outputs = original  # preserve even inherited non-sorted order exactly
            else:
                outputs = [dict(video_id=r['segment_id'], **{k: p['candidate'][k] for k in ('frame_id', 'x', 'y')}) for p in chosen]
            assert len(outputs) == len(original)
            predictions.extend(outputs)
            changes.extend(dict(video_id=r['video_id'], segment_id=r['segment_id'], **d) for d in decisions)
        prediction_path = out / 'predictions.jsonl'
        prediction_path.write_bytes(''.join(json.dumps(p, allow_nan=False) + '\n' for p in predictions).encode())
        changes_path = out / 'decisions.json'
        dump(changes_path, changes)
        # Seal output bytes before consulting any event annotations.
        sealed_prediction_sha = sha(prediction_path)
        dump(out / 'selection_receipt.json', dict(sealed_at=now(), protocol_sha256=sha(protocol_path),
            script_sha256=sha(__file__), module_sha256=sha(module_path),
            loaded_development_segments=loaded, prediction_sha256=sealed_prediction_sha,
            decisions_sha256=sha(changes_path), counts=dict(gates), guard_checks=guard_checks,
            confirmation_features_opened=0, labels_passed_to_selector=False,
            model_forwards=0, training_runs=0, inherited_score_seed=protocol['seed']))
        state['stage'] = 'development_annotation_evaluation'
        dump(out / 'run_status.json', state)
        sys.path.insert(0, str(TASK))
        from participant.event_verifier_v001.interval_loss import clusters
        bysegment = defaultdict(list)
        for p in predictions:
            bysegment[p['video_id']].append(p)
        totals = {arm: Counter() for arm in ('parent', 'candidate')}
        details = []
        all_lost = []
        all_gained = []
        eligible_bysegment = {}
        for r in entries:
            groups, excluded = clusters(r['events'], r['unknown_frames'])
            events = [e for group in groups for e in group['events']]
            eligible_bysegment[r['segment_id']] = events
            arms = dict(parent=coverage(events, parents[r['segment_id']]),
                        candidate=coverage(events, bysegment[r['segment_id']]))
            for arm, metrics in arms.items():
                totals[arm].update(eligible_landings=metrics['eligible_landings'],
                                   one_to_one_covered_landings=metrics['one_to_one_covered_landings'])
                totals[arm].update(metrics['categories'])
            old = set(arms['parent']['individually_covered_ids'])
            new = set(arms['candidate']['individually_covered_ids'])
            lost, gained = sorted(old - new), sorted(new - old)
            all_lost.extend(dict(segment_id=r['segment_id'], event_id=e) for e in lost)
            all_gained.extend(dict(segment_id=r['segment_id'], event_id=e) for e in gained)
            details.append(dict(segment_id=r['segment_id'], video_id=r['video_id'],
                                arms=arms, lost_ids=lost, gained_ids=gained,
                                excluded_events=len(excluded)))
        for d in changes:
            events = eligible_bysegment[d['segment_id']]
            for name in ('old', 'new'):
                f = d[name]['candidate']['frame_id']
                d[name + '_annotated_contacts'] = [dict(event_id=e['event_id'], kind=e['kind']) for e in events if f in e['frames']]
        assert sha(prediction_path) == sealed_prediction_sha
        old, new = totals['parent'], totals['candidate']
        improved = (new['one_to_one_covered_landings'] > old['one_to_one_covered_landings'] or
                    new['hit_only_interval'] < old['hit_only_interval'])
        proceed = (not all_lost and new['one_to_one_covered_landings'] >= old['one_to_one_covered_landings'] and
                   new['hit_only_interval'] <= old['hit_only_interval'] and improved)
        report = dict(evaluated_at=now(), scope='Development annotated intervals only; not full-video FP/F1 or official score',
            changed_events=len(changes), changed_videos=len({d['video_id'] for d in changes}),
            totals={arm: dict(v) for arm, v in totals.items()},
            lost_landing_ids=all_lost, gained_landing_ids=all_gained,
            changes=changes, segments=details, proceed_to_confirmation=proceed,
            no_background_truth_assumed=True, coordinate_accuracy_or_validity_evaluated=False,
            confirmation_performance_read=False, official_score=None, full_inference_fps=None,
            decision='Freeze for confirmation' if proceed else 'Keep parent; stop this fixed pair policy without a parameter sweep')
        dump(out / 'development_evaluation.json', report)
        state.update(status='ok', exit_code=0, finished_at=now())
        print({k: v for k, v in report.items() if k not in ('changes', 'segments')})
    except BaseException as ex:
        state.update(status='failed', exit_code=1, finished_at=now(), error=repr(ex))
        raise
    finally:
        dump(out / 'run_status.json', state)
        (out / 'exit_code.txt').write_bytes((str(state['exit_code']) + '\n').encode())


if __name__ == '__main__':
    main()
