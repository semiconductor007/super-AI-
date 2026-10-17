"""Conservative independent-side impulse check on original observations.

No GT, scene IDs, angle, models, coordinate corrections or temporal refill.
This consistency heuristic is not a calibrated event error probability.
"""
import math


def _identity(event):
    return event['frame_id'], event['x'], event['y']


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _points(raw_rows, fps):
    points = []
    seen = set()
    for row in raw_rows:
        if row.get('center_is_padding'):
            continue
        f, p = row.get('observed_frame_id'), row.get('detection')
        if not isinstance(f, int) or isinstance(f, bool) or f < 0 or f in seen:
            return None
        seen.add(f)
        if p is None:
            continue
        if not all(_finite(p.get(k)) for k in ('x', 'y', 'conf')) or not 0 <= p['conf'] <= 1:
            return None
        if p['conf'] >= .75:
            points.append(dict(frame_id=f, x=p['x'], y=p['y'], timestamp_sec=f/fps))
    if any(b['frame_id'] <= a['frame_id'] for a, b in zip(points, points[1:])):
        return None
    return points


def filter_events(events, diagnostics, fps):
    """Return original-coordinate subset plus reasons; unknown evidence keeps.

    Only the frozen manifest clock is currently supported. Other timestamp
    sources retain all events rather than invent timestamps for derivatives.
    """
    automatic = diagnostics.get('automatic_z', {})
    z_events = {_identity(p) for p in automatic.get('events', [])}
    clock_ok = (_finite(fps) and fps > 0
                and diagnostics.get('timestamp_source') == 'manifest_frame_clock')
    points = _points(diagnostics.get('raw_detections', []), fps) if clock_ok else None
    by_frame = {p['frame_id']: i for i, p in enumerate(points)} if points is not None else {}
    kept, decisions = [], []
    for event in events:
        decision = dict(event=dict(event), kept=True)
        f = event['frame_id']
        if _identity(event) in z_events:
            decision['reason'] = 'direct_z_event_protected'
        elif points is None:
            decision['reason'] = 'unknown_clock_or_invalid_observations_keep'
        elif f not in by_frame:
            decision['reason'] = 'event_observation_unknown_keep'
        else:
            j = by_frame[f]
            p = points[j]
            if (event['x'], event['y']) != (p['x'], p['y']):
                decision['reason'] = 'different_coordinate_hypothesis_keep'
            elif j < 2 or j+2 >= len(points):
                decision['reason'] = 'five_real_points_unavailable_keep'
            else:
                seq = points[j-2:j+3]
                gaps = [b['timestamp_sec']-a['timestamp_sec'] for a,b in zip(seq,seq[1:])]
                spans = [seq[2]['timestamp_sec']-seq[0]['timestamp_sec'],
                         seq[4]['timestamp_sec']-seq[2]['timestamp_sec']]
                decision.update(support_frame_ids=[p['frame_id'] for p in seq],
                                gaps_sec=gaps, side_spans_sec=spans)
                if min(gaps) <= 0 or max(gaps) > .08+1e-9 or max(spans) > .16+1e-9:
                    decision['reason'] = 'support_gap_or_span_unknown_keep'
                else:
                    velocities = [[(b[k]-a[k])/(25*dt) for k in ('x','y')]
                                  for a,b,dt in zip(seq,seq[1:],gaps)]
                    local = [velocities[2][k]-velocities[1][k] for k in (0,1)]
                    outer = [velocities[3][k]-velocities[0][k] for k in (0,1)]
                    dot = sum(a*b for a,b in zip(local,outer))
                    finite = all(math.isfinite(v) for v in (*local,*outer,dot))
                    # Four differenced velocities can manufacture tiny opposite
                    # impulses on perfectly uniform motion. Bound arithmetic
                    # roundoff from the velocity scale; this is not a fitted
                    # motion magnitude gate (works on fixed Python 3.10 too).
                    velocity_scale = max(1., *(abs(v) for xy in velocities for v in xy))
                    error = 32. * math.ulp(velocity_scale)
                    dot_roundoff = (2.*error*(math.hypot(*local)+math.hypot(*outer))
                                    + 2.*error*error)
                    reject = finite and math.isfinite(dot_roundoff) and dot < -dot_roundoff
                    decision.update(local_delta=local if finite else None,
                                    outer_delta=outer if finite else None,
                                    impulse_dot=dot if finite else None, kept=not reject,
                                    dot_roundoff_bound=dot_roundoff if math.isfinite(dot_roundoff) else None,
                                    reason='opposing_independent_impulses' if reject else
                                    'consistent_or_zero_impulses_keep' if finite else 'nonfinite_motion_unknown_keep')
        if decision['kept']:
            kept.append(dict(event))
        decisions.append(decision)
    return kept, decisions
