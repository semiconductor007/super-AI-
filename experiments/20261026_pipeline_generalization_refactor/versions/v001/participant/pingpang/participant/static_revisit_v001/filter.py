"""Frozen, bounded final-event filter. No learning, image inputs or GT access."""
import bisect
import math


CONFIG = dict(confidence=0.75, reference_width=1920, reference_height=1080,
              window_side_sec=2.0, max_window_observations=4096,
              link_radius_px=3.0, max_centroid_radius_px=3.0,
              minimum_members=5, minimum_visits=3, minimum_span_sec=1.0,
              coordinate_tolerance_px=1e-4)


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _frame(value):
    return _finite(value) and value >= 0 and value == int(value)


def _observations(raw):
    """Deduplicate real observations. Conflicting rows cannot support a deletion."""
    values, conflicts = {}, set()
    invalid = duplicates = 0
    for row in raw:
        if row.get('center_is_padding'):
            continue
        f, d = row.get('observed_frame_id'), row.get('detection')
        if not _frame(f):
            invalid += 1
            continue
        f = int(f)
        if d is not None and all(_finite(d.get(k)) for k in ('x', 'y', 'conf')):
            value = (d['x'], d['y'], d['conf'])
        else:
            value = None
        if f in values:
            duplicates += 1
            if values[f] != value:
                conflicts.add(f)
        else:
            values[f] = value
    out = {f: v for f, v in values.items()
           if f not in conflicts and v is not None and v[2] >= CONFIG['confidence']}
    return out, dict(invalid_rows=invalid, duplicate_rows=duplicates,
                     conflicting_frames=len(conflicts), confident_unique_frames=len(out))


def _component(points, seed):
    """Grid-accelerated connected component containing the event observation."""
    r = CONFIG['link_radius_px']
    cells, buckets = [], {}
    for i, (x, y) in enumerate(points):
        cell = (math.floor(x/r), math.floor(y/r))
        cells.append(cell)
        buckets.setdefault(cell, []).append(i)
    visited, stack = {seed}, [seed]
    while stack:
        j = stack.pop()
        x, y = points[j]
        cx, cy = cells[j]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for k in buckets.get((cx+dx, cy+dy), ()):
                    if k not in visited and math.hypot(points[k][0]-x, points[k][1]-y) <= r:
                        visited.add(k)
                        stack.append(k)
    return sorted(visited)


def apply_filter(events, raw, *, width, height, fps):
    """Return original event values plus compact, explicit keep/delete evidence."""
    original = sorted((dict(p) for p in events), key=lambda p: p['frame_id'])
    report = dict(version='v001', config=dict(CONFIG), deleted=[], decisions=[],
                  coordinate_changes=False, adds_events=False, new_gpu_forwards=0)
    if not original:
        report['reason'] = 'no_events'
        return [], report
    if not all(_finite(v) and v > 0 for v in (width, height, fps)):
        report.update(reason='unknown_geometry_or_clock',
                      decisions=[dict(event=p, kept=True, reason='unknown_geometry_or_clock') for p in original])
        return original, report
    observed, report['observation_stats'] = _observations(raw)
    frames = sorted(observed)
    sx, sy = CONFIG['reference_width']/width, CONFIG['reference_height']/height
    coordinates = {f: (observed[f][0]*sx, observed[f][1]*sy) for f in frames}
    final = []
    for event in original:
        decision = dict(event=event, kept=True)
        f = event.get('frame_id')
        if not _frame(f) or not all(_finite(event.get(k)) for k in ('x', 'y')):
            decision['reason'] = 'unknown_event_coordinates'
        elif f not in coordinates:
            decision['reason'] = 'missing_event_observation'
        else:
            q = coordinates[f]
            delta = max(abs(event['x']*sx-q[0]), abs(event['y']*sy-q[1]))
            if delta > CONFIG['coordinate_tolerance_px']:
                decision['reason'] = 'event_is_not_raw_observation'
            else:
                a = bisect.bisect_left(frames, f-CONFIG['window_side_sec']*fps)
                b = bisect.bisect_right(frames, f+CONFIG['window_side_sec']*fps)
                if b-a > CONFIG['max_window_observations']:
                    decision['reason'] = 'window_observation_limit'
                elif b-a < CONFIG['minimum_members']:
                    decision['reason'] = 'insufficient_window_observations'
                else:
                    local_frames = frames[a:b]
                    points = [coordinates[g] for g in local_frames]
                    group = _component(points, bisect.bisect_left(local_frames, f))
                    members = [local_frames[i] for i in group]
                    center = [sum(points[i][k] for i in group)/len(group) for k in (0, 1)]
                    max_radius = max(math.hypot(points[i][0]-center[0], points[i][1]-center[1]) for i in group)
                    visits = 1 + sum(y > x+1 for x, y in zip(members, members[1:]))
                    span = (members[-1]-members[0])/fps
                    decision.update(member_count=len(members), visit_count=visits,
                                    span_sec=span, max_centroid_radius_px=max_radius)
                    if len(members) < CONFIG['minimum_members']:
                        decision['reason'] = 'insufficient_component_members'
                    elif max_radius > CONFIG['max_centroid_radius_px']:
                        decision['reason'] = 'noncompact_component'
                    elif visits < CONFIG['minimum_visits']:
                        decision['reason'] = 'insufficient_separate_visits'
                    elif span+1e-9 < CONFIG['minimum_span_sec']:
                        decision['reason'] = 'insufficient_time_span'
                    else:
                        decision.update(kept=False, reason='compact_repeated_observation',
                                        member_frames=members, centroid_reference_px=center)
        report['decisions'].append(decision)
        if decision['kept']:
            final.append(event)
        else:
            report['deleted'].append(decision)
    return final, report
