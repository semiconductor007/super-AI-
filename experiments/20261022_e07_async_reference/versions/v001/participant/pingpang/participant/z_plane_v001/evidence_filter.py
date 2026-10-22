"""Conservative evidence checks; no labels, video IDs or model execution."""
import math


def identity(p):
    return p['frame_id'], p['x'], p['y']


def project(H, p):
    q = [sum(row[i] * (p[0], p[1], 1.)[i] for i in range(3)) for row in H]
    if not all(math.isfinite(v) for v in q) or abs(q[2]) < 1e-9:
        return None
    return q[0]/q[2], q[1]/q[2]


def outside_distance(point, quad):
    """Euclidean outside distance for a convex ordered polygon, zero inside."""
    crosses, distances = [], []
    for a, b in zip(quad, quad[1:]+quad[:1]):
        dx, dy = b[0]-a[0], b[1]-a[1]
        norm = dx*dx+dy*dy
        if norm < 1e-12:
            return None
        crosses.append(dx*(point[1]-a[1])-dy*(point[0]-a[0]))
        t = max(0., min(1., ((point[0]-a[0])*dx+(point[1]-a[1])*dy)/norm))
        distances.append(math.hypot(point[0]-a[0]-t*dx, point[1]-a[1]-t*dy))
    if all(c >= -1e-8 for c in crosses) or all(c <= 1e-8 for c in crosses):
        return 0.
    return min(distances)


def make_context(diagnostics):
    auto = diagnostics['automatic_z']
    chosen = next((r for r in auto.get('reference_review', [])
                   if r['frame_id'] == auto.get('reference_frame') and r['geometry']['usable']), None)
    return dict(auto=auto, chosen=chosen,
                windows={w['center']:w for w in auto.get('windows', [])},
                registration={r['frame_id']:r for r in auto.get('registration', [])},
                raw={r['observed_frame_id']:r['detection'] for r in diagnostics['raw_detections']
                     if not r['center_is_padding']},
                z_events={identity(p) for p in auto.get('events', [])})


def evidence(p, context):
    f = p['frame_id']
    if identity(p) in context['z_events']:
        return dict(eligible=False, reason='z_event_protected', reject_plane=False, reject_height=False)
    if context['chosen'] is None:
        return dict(eligible=False, reason='geometry_unknown_keep', reject_plane=False, reject_height=False)
    chosen = context['chosen']
    quad = [chosen['keypoints_xy'][i] for i in (0, 1, 5, 4)]
    plane_records = []
    for g in (f-1, f, f+1):
        raw, reg = context['raw'].get(g), context['registration'].get(g)
        if raw is None or raw['conf'] < .75 or reg is None or reg.get('status') != 'accepted':
            plane_records.append(dict(frame_id=g, state='unknown'))
            continue
        warped = project(reg['H_source_to_reference'], (raw['x'], raw['y']))
        distance = outside_distance(warped, quad) if warped is not None else None
        # Engineering uncertainty allowance, NOT a calibrated confidence bound:
        # three times the pre-existing table quality residual limit, plus twice
        # the held-out registration p75 residual. No scoring tolerance is used.
        reg_error = reg.get('stats', {}).get('holdout_p75_px')
        if reg_error is None and reg.get('reason') == 'reference_identity':
            reg_error = 0.
        if reg_error is None or not math.isfinite(reg_error) or reg_error < 0:
            plane_records.append(dict(frame_id=g, state='unknown_registration_uncertainty'))
            continue
        margin = 3. * chosen['geometry']['limit_px'] + 2. * reg_error
        plane_records.append(dict(frame_id=g, state='known' if distance is not None else 'unknown',
                                  outside_px=distance, margin_px=margin,
                                  reject=distance is not None and distance > margin))
    plane = all(r.get('reject') is True for r in plane_records)
    heights = []
    for center in (f-1, f, f+1):
        w = context['windows'].get(center)
        if w is None or w['status'] != 'inferred' or f not in w['frames']:
            heights.append(dict(center=center, state='unknown'))
            continue
        z = w['z_bottom_m'][w['frames'].index(f)]
        heights.append(dict(center=center, state='known', z_at_event_m=z,
                            reject=math.isfinite(z) and z > .05))
    height = all(r.get('reject') is True for r in heights)
    return dict(eligible=True, plane_observations=plane_records,
                same_event_height_estimates=heights, reject_plane=plane,
                reject_height=height)


def filter_events(events, diagnostics, policy):
    if policy not in ('baseline', 'plane3', 'height3', 'both'):
        raise ValueError(policy)
    context = make_context(diagnostics)
    kept, decisions = [], []
    for p in events:
        e = evidence(p, context)
        reject = ((policy in ('plane3', 'both') and e['reject_plane']) or
                  (policy in ('height3', 'both') and e['reject_height']))
        if not reject:
            kept.append(dict(p))
        decisions.append(dict(event=dict(p), kept=not reject, evidence=e))
    return kept, decisions
