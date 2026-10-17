"""One frozen confirmation inference/selection pass followed by interval evaluation."""
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from common import EXP, TASK, read, dump, sha, now, check_lock
from run_pair_selection import coverage


def main():
    import numpy as np
    import torch
    check_lock()
    protocol_path = EXP / 'analysis/confirmation_protocol_v001.json'
    cfg = read(protocol_path)
    request_path = EXP / 'analysis/confirmation_request_v001.json'
    assert sha(request_path) == cfg['request_sha256']
    request = read(request_path)
    source = EXP / cfg['module_relative_path']
    assert sha(source) == cfg['module_sha256']
    spec = importlib.util.spec_from_file_location('confirmed_pair_selection', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checkpoint = EXP / 'runs/pilot_v001_pilot/temporal_best.pth'
    assert sha(checkpoint) == cfg['checkpoint_sha256']
    torch.set_num_threads(2)
    torch.backends.mkldnn.enabled = False
    sys.path.insert(0, str(TASK))
    from participant.event_verifier_v001.models import create
    ck = torch.load(checkpoint, map_location='cpu', weights_only=True)
    assert ck['seed'] == cfg['seed'] and ck['epoch'] == cfg['checkpoint_epoch']
    assert ck['protocol_sha256'] == sha(EXP / 'protocol.json')
    model = create('temporal', ck['features'])
    model.load_state_dict(ck['model_state_dict'], strict=True)
    model.eval()
    assets_path = EXP / 'runs/confirmation_assets_v001/assets.json'
    assets_receipt = read(EXP / 'runs/confirmation_assets_v001/receipt.json')
    assert sha(assets_path) == assets_receipt['assets_sha256']
    assert assets_path.stat().st_size == assets_receipt['bytes']
    assets = read(assets_path)
    assert assets['role'] == 'confirmation' and assets['request_sha256'] == sha(request_path)
    cache = EXP / 'runs/pilot_v001_features'
    assert sha(cache / 'index.json') == cfg['cache_index_sha256']
    assert sha(EXP / 'analysis/split.json') == cfg['split_sha256']
    entries = [r for r in read(cache / 'index.json')['segments'] if r['segment_id'] in request['segments']]
    assert [r['segment_id'] for r in entries] == request['segments']
    assert set(assets['records']) == set(request['segments'])
    index = read(cache / 'index.json')
    feature_names = index['features']
    parent = defaultdict(list)
    for line in (cache / 'predictions.jsonl').read_text(encoding='utf8').splitlines():
        p = json.loads(line)
        if p['video_id'] in assets['records']:
            parent[p['video_id']].append(p)
    out = EXP / 'runs/confirmation_selection_v001'
    out.mkdir(exist_ok=False)
    state = dict(status='running', started_at=now(), stage='label_free_confirmation_selection')
    dump(out / 'run_status.json', state)
    try:
        predictions = []
        changes = []
        counts = Counter()
        probabilities = {}
        for r in entries:
            path = cache / r['path']
            assert sha(path) == r['sha256']
            with np.load(path, allow_pickle=False) as z:
                x = z['features'].copy()
            with torch.no_grad():
                p = torch.softmax(model((torch.from_numpy(x) - ck['mean']) / ck['std']), -1).numpy()
            probabilities[r['segment_id']] = p
            record = assets['records'][r['segment_id']]
            rows = [dict(segment_id=r['segment_id'], candidate=c,
                         conditional_landing_score=float(p[c['frame_id'], 1])) for c in record['book']]
            geometry = {(e['event']['frame_id'], e['event']['x'], e['event']['y']): e['kept']
                        for e in record['e06_geometry']}
            assert len(geometry) == len(rows)
            selected_ids = {(c['candidate']['frame_id'], c['candidate']['x'], c['candidate']['y'])
                            for c in rows if 'final' in c['candidate']['stages']}
            assert selected_ids == {(p['frame_id'], p['x'], p['y']) for p in parent[r['segment_id']]}
            context = [dict(observed=bool(f[feature_names.index('observed')]),
                            turn_known=bool(f[feature_names.index('turn_known')])) for f in x]
            chosen, decisions, diagnostics = module.choose(rows, context, r['frames'], cfg['config'], geometry)
            counts.update(diagnostics)
            if decisions:
                values = [dict(video_id=r['segment_id'], **{k: c['candidate'][k] for k in ('frame_id', 'x', 'y')}) for c in chosen]
            else:
                values = parent[r['segment_id']]
            assert len(values) == len(parent[r['segment_id']])
            predictions.extend(values)
            changes.extend(dict(video_id=r['video_id'], segment_id=r['segment_id'], **d) for d in decisions)
        prediction_path = out / 'predictions.jsonl'
        prediction_path.write_bytes(''.join(json.dumps(p, allow_nan=False) + '\n' for p in predictions).encode())
        dump(out / 'decisions.json', changes)
        sealed_sha = sha(prediction_path)
        dump(out / 'selection_receipt.json', dict(sealed_at=now(), protocol_sha256=sha(protocol_path),
            module_sha256=sha(source), checkpoint_sha256=sha(checkpoint), script_sha256=sha(__file__),
            assets_sha256=sha(assets_path), prediction_sha256=sealed_sha,
            loaded_confirmation_segments=request['segments'], counts=dict(counts),
            labels_passed_to_selector=False, model_forwards=len(entries), training_runs=0,
            scope='CPU head inference over cached genuine V002 inputs; not full-video model inference FPS'))
        # All outputs are immutable before annotations are used for evaluation.
        state['stage'] = 'one_shot_confirmation_annotation_evaluation'
        dump(out / 'run_status.json', state)
        from participant.event_verifier_v001.interval_loss import clusters, KINDS
        candidate = defaultdict(list)
        for p in predictions:
            candidate[p['video_id']].append(p)
        totals = dict(parent=Counter(), candidate=Counter())
        losses = []
        gains = []
        details = []
        bysegment = {}
        confusion = [[0, 0], [0, 0]]
        for r in entries:
            groups, excluded = clusters(r['events'], r['unknown_frames'])
            events = [e for g in groups for e in g['events']]
            bysegment[r['segment_id']] = events
            arms = dict(parent=coverage(events, parent[r['segment_id']]), candidate=coverage(events, candidate[r['segment_id']]))
            for arm, metrics in arms.items():
                totals[arm].update(eligible_landings=metrics['eligible_landings'],
                                   one_to_one_covered_landings=metrics['one_to_one_covered_landings'])
                totals[arm].update(metrics['categories'])
            old = set(arms['parent']['individually_covered_ids'])
            new = set(arms['candidate']['individually_covered_ids'])
            lost, gained = sorted(old - new), sorted(new - old)
            losses.extend(dict(segment_id=r['segment_id'], event_id=e) for e in lost)
            gains.extend(dict(segment_id=r['segment_id'], event_id=e) for e in gained)
            details.append(dict(segment_id=r['segment_id'], arms=arms, lost_ids=lost, gained_ids=gained, excluded_events=len(excluded)))
            for e in events:
                probability = probabilities[r['segment_id']][e['frames']].mean(0)
                confusion[KINDS[e['kind']]][int(probability.argmax())] += 1
        for d in changes:
            for name in ('old', 'new'):
                f = d[name]['candidate']['frame_id']
                d[name + '_annotated_contacts'] = [dict(event_id=e['event_id'], kind=e['kind'])
                    for e in bysegment[d['segment_id']] if f in e['frames']]
        old, new = totals['parent'], totals['candidate']
        improvement = new['one_to_one_covered_landings'] > old['one_to_one_covered_landings'] or new['hit_only_interval'] < old['hit_only_interval']
        passed = (not losses and new['one_to_one_covered_landings'] >= old['one_to_one_covered_landings'] and
                  new['hit_only_interval'] <= old['hit_only_interval'] and improvement)
        assert sha(prediction_path) == sealed_sha
        report = dict(evaluated_at=now(), scope='One-shot grouped internal confirmation; exact annotated time intervals only',
            changed_events=len(changes), changed_videos=len({d['video_id'] for d in changes}),
            totals={arm: dict(v) for arm, v in totals.items()}, lost_landing_ids=losses, gained_landing_ids=gains,
            changes=changes, segments=details, conditional_known_contact_confusion=confusion,
            confirmation_gate_passed=passed, coordinate_accuracy_or_validity_evaluated=False,
            no_full_video_precision_or_f1=True, official_score=None, full_inference_fps=None,
            decision='Eligible for fixed public regression and full runtime integration checks' if passed
                     else 'Not adopted; keep parent, do not tune on confirmation')
        dump(out / 'confirmation_evaluation.json', report)
        state.update(status='ok', exit_code=0, finished_at=now())
        print({k: v for k, v in report.items() if k not in ('changes', 'segments')})
    except BaseException as ex:
        state.update(status='failed', exit_code=1, error=repr(ex), finished_at=now())
        raise
    finally:
        dump(out / 'run_status.json', state)
        (out / 'exit_code.txt').write_bytes((str(state['exit_code']) + '\n').encode())


if __name__ == '__main__':
    main()
