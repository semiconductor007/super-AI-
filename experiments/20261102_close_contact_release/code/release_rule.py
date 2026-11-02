"""One label-blind, full-video cached counterfactual; NOT a runtime entry."""
from collections import defaultdict
import math


def horizontal_gate(record, detections, pts):
    """Nearest qualified neighbours are fixed by the first parent audit record."""
    fids = [record['previous_accepted_input'], record['candidate_input_frame'],
            record['next_accepted_input']]
    if not (fids[0] < fids[1] < fids[2]):
        return False, {'reason': 'invalid_support_order'}
    source = [fid - 1 for fid in fids]
    if any(fid < 0 or fid >= len(pts) for fid in source):
        return False, {'reason': 'invalid_source_frame'}
    if any(fid < 0 or fid >= len(detections) for fid in fids):
        return False, {'reason': 'missing_detection'}
    balls = [detections[fid] for fid in fids]
    if any(ball is None or not (ball.get('conf', 0) >= .75) for ball in balls):
        return False, {'reason': 'unqualified_support'}
    times = [pts[fid] for fid in source]
    xs = [ball['x'] for ball in balls]
    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in times + xs):
        return False, {'reason': 'nonfinite_support'}
    dt_left, dt_right = times[1] - times[0], times[2] - times[1]
    if not math.isfinite(dt_left) or not math.isfinite(dt_right):
        return False, {'reason': 'nonfinite_time_difference'}
    if dt_left <= 0 or dt_right <= 0:
        return False, {'reason': 'nonpositive_time'}
    vx_left, vx_right = (xs[1] - xs[0]) / dt_left, (xs[2] - xs[1]) / dt_right
    if not math.isfinite(vx_left) or not math.isfinite(vx_right):
        return False, {'reason': 'nonfinite_velocity'}
    ok = ((vx_left > 0 and vx_right > 0) or (vx_left < 0 and vx_right < 0))
    return ok, {'reason': 'same_horizontal_sign' if ok else 'horizontal_sign_not_same',
                'support_input_frames': fids, 'support_source_frames': source,
                'source_pts': times, 'x': xs, 'dt_seconds': [dt_left, dt_right],
                'vx_native_px_per_second': [vx_left, vx_right]}


def select(candidates, detections, pts, parent):
    """Keep the virtual parent's state/output; decide only after finish_video."""
    parent_by_frame = {r['frame_id']: r for r in parent}
    assert len(parent_by_frame) == len(parent)
    diagnostics, groups = [], defaultdict(list)
    seen = set()
    for record in candidates:
        fid = record['candidate_input_frame']
        # AuditP1 already emits one first-qualified record per candidate.
        if fid in seen:
            raise ValueError('Repeated first-qualification record')
        seen.add(fid)
        frame = record['candidate_native_frame']
        assert frame == fid - 1
        if frame in parent_by_frame:
            continue
        item = {'candidate_input_frame': fid, 'frame_id': frame,
                'blocker_input_frame': record['last_emit_input_before'],
                'at_input_frame': record['at_input_frame'], 'phase': record['phase'],
                'need_future': record['need_future'], 'branch': record['independent_branch']}
        diagnostics.append(item)
        gap = fid - item['blocker_input_frame']
        if not (record['reason'] == 'minimum_gap' and record['independent_branch'] == 'original'
                and record['local_maximum'] and record['original_amplitudes_pass'] and 0 < gap < 10):
            item['decision'] = 'outside_original_gap_release'
            continue
        assert item['blocker_input_frame'] - 1 in parent_by_frame
        assert gap == record['gap_input_frames']
        ok, support = horizontal_gate(record, detections, pts)
        item['horizontal_support'] = support
        if not ok:
            item['decision'] = 'abstain_horizontal_gate'
            continue
        groups[item['blocker_input_frame']].append(item)
    added = []
    for blocker, group in groups.items():
        unique_frames = {r['frame_id'] for r in group}
        assert len(unique_frames) == len(group)
        for item in group:
            item['same_blocker_eligible_count'] = len(unique_frames)
            item['decision'] = 'release_unique' if len(unique_frames) == 1 else 'abstain_ambiguous_window'
        if len(unique_frames) == 1:
            item = group[0]
            ball = detections[item['candidate_input_frame']]
            added.append({'frame_id': item['frame_id'], 'x': ball['x'], 'y': ball['y']})
    output = sorted([dict(r) for r in parent] + added, key=lambda r: r['frame_id'])
    assert len({r['frame_id'] for r in output}) == len(output)
    assert all(r in output for r in parent)
    assert all(math.isfinite(r[k]) for r in output for k in ('x', 'y'))
    return output, diagnostics
