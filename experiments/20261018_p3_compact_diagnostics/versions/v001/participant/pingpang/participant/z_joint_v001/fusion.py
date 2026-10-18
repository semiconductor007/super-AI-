"""Keep old fusion; add spatially separate 2D with existing z-valley, XY and original-height support."""
import math


def baseline_fuse(primary, secondary):
    out = [dict(p) for p in primary]
    additions = []
    for p in sorted(secondary, key=lambda x: x['frame_id']):
        if all(abs(p['frame_id'] - q['frame_id']) >= 10 for q in out):
            out.append(dict(p))
            additions.append(dict(p))
    return sorted(out, key=lambda p: p['frame_id']), additions


def pair_evidence(p, q, width, height):
    if width <= 0 or height <= 0:
        raise ValueError('Positive image dimensions required')
    if not all(math.isfinite(x) for x in [p['x'],p['y'],q['x'],q['y'],width,height]):
        raise ValueError('Finite coordinates and dimensions required')
    dt = abs(p['frame_id'] - q['frame_id'])
    distance = math.hypot(p['x'] - q['x'], p['y'] - q['y'])
    threshold = 100. * math.hypot(width, height) / math.hypot(1920, 1080)
    short, nearby = dt <= 2, dt < 10 and distance <= threshold
    return dict(other_frame_id=q['frame_id'], other_x=q['x'], other_y=q['y'],
                dt_frames=dt, distance_px=distance, spatial_threshold_px=threshold,
                conflict=short or nearby,
                reason='within_2_frames' if short else
                'within_10_frames_and_spatial_radius' if nearby else 'no_conflict')


def supported_fuse(primary, secondary, valleys, width, height):
    baseline, _ = baseline_fuse(primary, secondary)
    out = [dict(p) for p in baseline]
    origins = ['original_fusion'] * len(out)
    additions, decisions = [], []
    for order, p in enumerate(sorted(secondary, key=lambda x: x['frame_id'])):
        if p in baseline:
            decisions.append(dict(secondary_order=order, candidate=dict(p), decision='already_original_output'))
            continue
        comparisons = [dict(pair_evidence(p,q,width,height), other_source=origin)
                       for q,origin in zip(out,origins)]
        conflicts = [x for x in comparisons if x['conflict']]
        nearby_valleys = [dict(v) for v in valleys if abs(v['frame_id']-p['frame_id']) <= 1]
        supports = [v for v in nearby_valleys if v.get('xy_pass') is True and v.get('height_pass') is True]
        accepted = not conflicts and bool(supports)
        reason = ('spatiotemporal_conflict' if conflicts else
                  'no_existing_xy_and_height_pass_z_valley_within_1_frame' if not supports else
                  'spatially_separate_and_existing_z_valley_supported')
        decisions.append(dict(secondary_order=order,candidate=dict(p),accepted=accepted,
                              decision=reason,comparisons=comparisons,conflicts=conflicts,
                              nearby_z_valleys=nearby_valleys,supporting_z_valleys=supports,
                              height_test_used=True))
        if accepted:
            out.append(dict(p));origins.append('supported_2d_addition');additions.append(dict(p))
    return sorted(out,key=lambda x:x['frame_id']),additions,decisions
