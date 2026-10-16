"""Fixed spatially-freed gaps; ten-frame guard is never relaxed.

Standalone participant runtime; retained projection heuristics are not physical proof.
Preserve all old outputs. Do not shift coordinates or select from GT.
"""
import math


def valid_points(observations):
    return [p for p in observations if p.get('visible', True)
            and all(k in p for k in ('x', 'y', 'timestamp_sec', 'confidence'))
            and p['confidence'] >= .75]


def velocity(a, b):
    dt = b['timestamp_sec'] - a['timestamp_sec']
    if dt <= 0 or dt > .08 + 1e-9:
        return None
    return [(b[k]-a[k])/(25*dt) for k in ('x', 'y')]


def upward_continuous(candidate, points):
    j = next((i for i, p in enumerate(points)
              if p['frame_id'] == candidate['frame_id']), None)
    if j is None or j < 2 or j+2 >= len(points):
        return dict(passed=False, reason='five_real_points_unavailable')
    seq = points[j-2:j+3]
    if max(seq[2]['timestamp_sec']-seq[0]['timestamp_sec'],
           seq[4]['timestamp_sec']-seq[2]['timestamp_sec']) > .16+1e-9:
        return dict(passed=False, reason='support_span')
    v = [velocity(a, b) for a, b in zip(seq, seq[1:])]
    if any(p is None for p in v):
        return dict(passed=False, reason='support_gap')
    delta = [v[2][k]-v[1][k] for k in (0, 1)]
    side_delta = [v[3][k]-v[0][k] for k in (0, 1)]
    # Signs and dominance are structural assumptions, not fitted scores.
    upward = all(d[1] < 0 and abs(d[1]) >= abs(d[0])
                 for d in (delta, side_delta))
    horizontal = v[1][0]*v[2][0] > 0 and v[0][0]*v[3][0] > 0
    return dict(passed=upward and horizontal,
                reason='upward_and_horizontal_continuity' if upward and horizontal
                else 'impulse_or_continuity_rejected',
                support_frame_ids=[p['frame_id'] for p in seq],
                velocities=v, delta=delta, side_delta=side_delta)


def release(baseline, candidates, observations, spatial_keep):
    """Return old final outputs plus qualifying blocked R peaks, chronological."""
    if any(b['frame_id'] < a['frame_id'] for a, b in zip(candidates, candidates[1:])):
        raise ValueError('Candidates must be chronological')
    points = valid_points(observations)
    result = [dict(p) for p in baseline]
    added, decisions = [], []
    for candidate in candidates:
        f = candidate['frame_id']
        decision = dict(frame_id=f)
        if any(abs(f-p['frame_id']) <= 1 for p in result):
            decision.update(accepted=False, reason='one_frame_duplicate_guard')
        else:
            evidence = upward_continuous(candidate, points)
            decision['evidence'] = evidence
            if not evidence['passed']:
                decision.update(accepted=False, reason=evidence['reason'])
            elif not spatial_keep(candidate):
                decision.update(accepted=False, reason='unchanged_e06_rejected')
            else:
                close = [p for p in result if abs(f-p['frame_id']) < 10]
                if close:
                    decision.update(accepted=False, reason='ten_frame_guard_preserved')
                else:
                    p = {k: candidate[k] for k in ('frame_id', 'x', 'y')}
                    result.append(p);added.append(p)
                    decision.update(accepted=True, reason='spatially_freed_gap')
        decisions.append(decision)
    result.sort(key=lambda p:p['frame_id'])
    assert all(p in result for p in baseline)
    return result, dict(additions=added, decisions=decisions,
                       baseline_all_outputs_preserved=True)
