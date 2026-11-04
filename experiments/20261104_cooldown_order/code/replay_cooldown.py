"""One fixed OOF comparison: joint hit veto before versus after P1 cooldown."""
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
HEADS = ROOT / 'experiments/20261103_robust_table_and_heads'
RESERVOIR = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001'


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    sys.modules[name] = value
    spec.loader.exec_module(value)
    return value


def qualified_order(row):
    a = row['availability']
    return (row['video_id'], a['phase'] == 'finish_video',
            a['recorded_at_input_frame'], row['native_frame'])


def replay(candidates, veto, gap=10):
    """Rejected hits never advance last_emit; every decision retains its blocker."""
    selected, trace, last = [], [], {}
    for c in sorted(candidates, key=qualified_order):
        cid, vid = c['candidate_id'], c['video_id']
        frame = c['center_observation']['input_frame']
        previous_frame, previous_id = last.get(vid, (-10000, None))
        if cid in veto:
            reason = 'joint_veto'
        elif frame - previous_frame < gap:
            reason = 'cooldown'
        else:
            reason = 'emit'
            selected.append(c)
            last[vid] = (frame, cid)
        trace.append({'candidate_id': cid, 'reason': reason,
                      'previous_selected_id': previous_id, 'input_gap': frame - previous_frame})
    return selected, trace


def event(c):
    return {'clip_id': c['video_id'], 'native_frame_id': c['native_frame'],
            'pts_seconds': c['native_pts_seconds'],
            'x': c['center_observation']['x'], 'y': c['center_observation']['y']}


def identity(p):
    return f"{p['clip_id']}:{p['native_frame_id']}"


def boundary_checks():
    def candidate(vid, f):
        return {'video_id': vid, 'native_frame': f, 'candidate_id': f'{vid}:{f}',
                'center_observation': {'input_frame': f + 1},
                'availability': {'phase': 'process_frame', 'recorded_at_input_frame': f + 3}}
    cs = [candidate('a', f) for f in (0, 8, 10, 18)] + [candidate('b', 0)]
    ids = lambda rows: [r['candidate_id'] for r in rows]
    # A true contact eight frames later remains blocked; exactly ten is accepted.
    assert ids(replay(cs, set())[0]) == ['a:0', 'a:10', 'b:0']
    # Removing an early blocker admits a later center and changes subsequent cooldown.
    assert ids(replay(cs, {'a:0'})[0]) == ['a:8', 'a:18', 'b:0']
    assert ids(replay(cs, {r['candidate_id'] for r in cs})[0]) == []


def main():
    out = EXP / 'runs/order_v001'
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    io = module('existing_oof_io', HEADS / 'code/evaluate_head_oof.py')
    status = {'started_utc': datetime.now(timezone.utc).isoformat(),
              'argv': sys.argv, 'completed': False, 'exit_code': 1}
    try:
        boundary_checks()
        policy = io.load(EXP / 'protocol.json')
        old_policy = io.load(HEADS / 'data/event_evaluation_protocol_v001.json')
        old_report = io.load(HEADS / 'runs/head_evaluation_v001/report.json')
        allowed = set(io.load(ROOT / 'experiments/20261102_research_foundation/data/development_videos.json')['video_ids'])
        io.require(len(allowed) == 121, 'Development pool changed')
        oof_path = HEADS / 'runs/head_training_v002/oof_predictions.jsonl'
        candidate_path = RESERVOIR / 'runtime/candidates.jsonl'
        timeline_path = ROOT / 'experiments/20261103_annotation_reuse/runs/reuse_prepare_v001/timeline.json'
        evaluator_path = ROOT / 'experiments/20261102_p1_time_selection/runs/coverage_mapping_v001/sealed_source/evaluation/evaluate_timeline.py'
        for path, expected in (
            (oof_path, old_report['source_seal']['oof_sha256']),
            (candidate_path, 'e0dbd1d60404107e3afcc70c255a30fb046daafdbdfc84631dbd31be578c6e43'),
            (timeline_path, old_policy['timeline_sha256']),
            (evaluator_path, old_policy['evaluator_sha256']),
        ):
            io.require(io.input_hash(path) == expected, 'Existing input changed: ' + str(path))
        candidates = io.allowed_rows(candidate_path, allowed)
        oof = io.allowed_rows(oof_path, allowed)
        by_id = {c['candidate_id']: c for c in candidates}
        io.require(len(by_id) == len(candidates) == len(oof) == 921, 'Candidate count differs')
        io.require(set(by_id) == {r['candidate_id'] for r in oof}, 'OOF coverage differs')
        for c in candidates:
            io.require(c['center_observation']['input_frame'] == c['native_frame'] + 1, 'Frame mapping changed')
            io.require(c['availability']['phase'] in ('process_frame', 'finish_video'), 'Unknown qualification phase')
        veto = {r['candidate_id'] for r in oof if io.decisions(r)['joint_delete']}
        evaluator = module('existing_frozen_timeline', evaluator_path)
        timeline = io.load(timeline_path)
        io.require(set(evaluator.validate_timeline(timeline)) == allowed, 'Timeline pool differs')
        parent, parent_trace = replay(candidates, set(), policy['cooldown_input_frames'])
        after = [c for c in parent if c['candidate_id'] not in veto]
        before, before_trace = replay(candidates, veto, policy['cooldown_input_frames'])
        arms = {'parent': parent, 'joint_after_cooldown': after, 'joint_before_cooldown': before}
        results, summary = {}, {}
        for arm, rows in arms.items():
            events = [event(c) for c in rows]
            with (out / f'{arm}_predictions.jsonl').open('x', encoding='utf-8') as f:
                for row in events:
                    f.write(json.dumps(row) + '\n')
            results[arm], summary[arm] = {}, {}
            for mode, tolerance in [('strict', 0.0), ('tolerance40ms', 0.040)]:
                score = evaluator.evaluate(timeline, events, tolerance)
                results[arm][mode] = score
                summary[arm][mode] = io.compact(score)
                io.save(out / arm / f'{mode}.json', score)
        # Verify the unchanged arms against already scored output, not a new matcher.
        for arm, old_arm in [('parent', 'parent'), ('joint_after_cooldown', 'joint')]:
            for mode in ('strict', 'tolerance40ms'):
                old = io.load(HEADS / f'runs/head_evaluation_v001/{old_arm}/{mode}.json')
                new = results[arm][mode]
                io.require(io.compact(new) == io.compact(old), 'Existing baseline metric differs')
                io.require({identity(p): (p['x'], p['y'], p['pts_seconds'], p['assessment']) for p in new['event_outcomes']} ==
                           {identity(p): (p['x'], p['y'], p['pts_seconds'], p['assessment']) for p in old['event_outcomes']},
                           'Existing baseline output differs')
        old_score, new_score = (results[a]['strict'] for a in ('joint_after_cooldown', 'joint_before_cooldown'))
        old_events = {identity(p): p for p in old_score['event_outcomes']}
        new_events = {identity(p): p for p in new_score['event_outcomes']}
        original_trace = {r['candidate_id']: r for r in parent_trace}
        new_trace = {r['candidate_id']: r for r in before_trace}
        changes = []
        for kind, ids, outcomes in [('added', new_events.keys() - old_events.keys(), new_events),
                                     ('removed', old_events.keys() - new_events.keys(), old_events)]:
            for cid in sorted(ids):
                changes.append({'change': kind, 'candidate_id': cid, 'event': outcomes[cid],
                                'parent_selection': original_trace[cid], 'new_selection': new_trace[cid]})
        io.save(out / 'changed_events.json', changes)
        io.save(out / 'selection_trace.json', before_trace)
        old_groups = {g['camera_family']: g for g in old_score['per_camera_family']}
        new_groups = {g['camera_family']: g for g in new_score['per_camera_family']}
        gains = [g for g in new_groups if new_groups[g]['f1'] > old_groups[g]['f1']]
        losses = [g for g in new_groups if new_groups[g]['f1'] < old_groups[g]['f1']]
        old_summary, new_summary = (summary[a]['strict'] for a in ('joint_after_cooldown', 'joint_before_cooldown'))
        gate = {'micro_f1_increased': new_summary['metrics']['f1'] > old_summary['metrics']['f1'],
                'macro_f1_not_lower': new_summary['family_macro_f1'] >= old_summary['family_macro_f1'],
                'at_least_two_gaining_families': len(gains) >= 2}
        report = {'completed': True, 'comparison': summary,
                  'changed_event_counts': dict(Counter(f"{r['change']}:{r['event']['assessment']}" for r in changes)),
                  'gaining_families': gains, 'losing_families': losses,
                  'screening': gate, 'advance_to_runtime_feasibility': all(gate.values()),
                  'baseline_outputs_and_metrics_reproduced': True,
                  'model_fits': 0, 'model_inference_calls': 0, 'evaluation_calls': 6,
                  'protected33_payloads': False, 'public15_scored': False, 'adopted': False,
                  'source_sha256': {str(p.relative_to(ROOT)): h for p, h in io.READ_INPUTS.items()},
                  'code_sha256': io.sha(Path(__file__)),
                  'replay_and_evaluation_wall_seconds': time.perf_counter() - start,
                  'claim': policy['claim']}
        io.save(out / 'report.json', report)
        io.save(EXP / 'analysis/comparison.json', report)
        status.update(completed=True, exit_code=0, report_sha256=io.sha(out / 'report.json'))
        print(json.dumps({'strict': {a: s['strict']['metrics'] for a, s in summary.items()},
                          'changes': report['changed_event_counts'], 'screening': gate}, ensure_ascii=False))
    except Exception:
        status['error'] = traceback.format_exc()
        print(status['error'], file=sys.stderr)
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter() - start)
        io.save(out / 'run_status.json', status)
    return status['exit_code']


if __name__ == '__main__':
    raise SystemExit(main())
