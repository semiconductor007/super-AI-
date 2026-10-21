"""Frozen long-gap check: missing evidence never suffices to reject an event.

Only a retained B0 event can be tested. Three actual ball observations on one
well-supported side, including the event, must independently lie outside the
reliable table. Direct z events and unknown evidence remain untouched.
"""
import math

try:
    from .strategies import key, make_context, distance_outside, warp
except ImportError:
    from strategies import key, make_context, distance_outside, warp


def _plane_at(frame_id, context):
    ref = context['ref']
    raw = context['raw'].get(frame_id)
    reg = context['regs'].get(frame_id)
    if ref is None or raw is None or raw['conf'] < .75 or reg is None or reg.get('status') != 'accepted':
        return dict(frame_id=frame_id, known=False, outside=False,
                    reason='geometry_observation_or_registration_unknown')
    residual = reg.get('stats', {}).get('holdout_p75_px')
    if residual is None and reg.get('reason') == 'reference_identity':
        residual = 0.
    if residual is None or not math.isfinite(residual) or residual < 0:
        return dict(frame_id=frame_id, known=False, outside=False,
                    reason='registration_uncertainty_unknown')
    point = warp(reg['H_source_to_reference'], raw)
    quad = [ref['keypoints_xy'][i] for i in (0, 1, 5, 4)]
    distance = distance_outside(point, quad) if point is not None else None
    margin = 3 * ref['geometry']['limit_px'] + 2 * residual
    return dict(frame_id=frame_id, known=distance is not None,
                distance_px=distance, margin_px=margin,
                outside=distance is not None and distance > margin)


def _check(event, context, baseline_keys, config, observed):
    if key(event) in context['protected']:
        return dict(reject=False, reason='direct_z_event_protected')
    if key(event) not in baseline_keys:
        return dict(reject=False, reason='not_original_B0_event')
    fps = context['fps']
    if fps is None or context['ref'] is None:
        return dict(reject=False, reason='clock_or_geometry_unknown')
    f = event['frame_id']
    if f not in observed:
        return dict(reject=False, reason='event_observation_unknown')
    j = observed.index(f)
    if j < 1 or j + 1 >= len(observed):
        return dict(reject=False, reason='original_neighbor_unknown')
    max_gap = config['max_neighbor_gap_sec']
    max_span = config['max_side_span_sec']
    gaps = [(f-observed[j-1])/fps, (observed[j+1]-f)/fps]
    if max(gaps) <= max_gap + 1e-9:
        return dict(reject=False, reason='no_long_gap', neighbor_gaps_sec=gaps)
    sides = []
    for direction in (-1, 1):
        indices = [j + direction * offset for offset in range(3)]
        if min(indices) < 0 or max(indices) >= len(observed):
            sides.append(dict(direction=direction, status='insufficient_side_observations', reject=False))
            continue
        frames = [observed[i] for i in indices]
        side_gaps = [abs(b-a)/fps for a, b in zip(frames, frames[1:])]
        span = abs(frames[-1]-frames[0])/fps
        if max(side_gaps) > max_gap + 1e-9 or span > max_span + 1e-9:
            sides.append(dict(direction=direction, status='side_support_unknown',
                              frames=frames, gaps_sec=side_gaps, span_sec=span, reject=False))
            continue
        evidence = [_plane_at(g, context) for g in frames]
        sides.append(dict(direction=direction, status='supported', frames=frames,
                          gaps_sec=side_gaps, span_sec=span, evidence=evidence,
                          reject=all(e['outside'] for e in evidence)))
    return dict(reject=any(s['reject'] for s in sides),
                reason='long_gap_requires_three_same_side_outside_observations',
                neighbor_gaps_sec=gaps, sides=sides)


def filter_events(events, diagnostics, meta):
    """Return unchanged-coordinate retained events and explicit decision records."""
    context = make_context(diagnostics, meta)
    cfg = diagnostics['e03']['config']
    if cfg['extra_side_points'] != 2:
        raise ValueError('Frozen policy requires existing two-observations-per-side support')
    observed = sorted(g for g, r in context['raw'].items()
                      if r is not None and r['conf'] >= cfg['confidence_threshold'])
    baseline_keys = {key(p) for p in diagnostics['baseline_events']}
    kept, decisions = [], []
    for p in events:
        evidence = _check(p, context, baseline_keys, cfg, observed)
        if not evidence['reject']:
            kept.append(dict(p))
        decisions.append(dict(event=dict(p), kept=not evidence['reject'], evidence=evidence))
    return kept, decisions
