"""Bounded static-observation filter on original frame identities and native PTS.

Pure, deterministic postprocessing: no models, files, labels or clock inference.
The caller supplies already-mapped observed_frame_id values. No frame offset is
applied here. Events are only kept or removed; their values and order survive.

This is one combined candidate: native-PTS windows/span plus confirmed-away
visits. Its effect cannot be attributed to either change without another study.
"""
from __future__ import annotations

import bisect
import math


# All original spatial, confidence, count, duration and bound constants remain
# unchanged from static_revisit_v001/filter.py (SHA256 d9531a813d44ec9084593e04dda3b53f1d4eecacceb92d3d858b3672b1a01407).
CONFIG = dict(confidence=0.75, reference_width=1920, reference_height=1080,
              window_side_sec=2.0, max_window_observations=4096,
              link_radius_px=3.0, max_centroid_radius_px=3.0,
              minimum_members=5, minimum_visits=3, minimum_span_sec=1.0,
              coordinate_tolerance_px=1e-4)
TIME_EPSILON_SECONDS = 1e-9


def _finite(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _frame(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _native_times(pts):
    if not isinstance(pts, (list, tuple)) or not pts:
        return None, 'missing_native_pts'
    if not all(_finite(value) for value in pts):
        return None, 'nonfinite_or_missing_native_pts'
    values = [float(value) for value in pts]
    if any(right <= left for left, right in zip(values, values[1:])):
        return None, 'nonincreasing_native_pts'
    return values, None


def _observations(raw, count):
    """Only unique, finite, confident original observations can justify removal.

    A missing/invalid detection conflicts with a different duplicate at the
    same frame. Such a frame supplies neither an event center nor away evidence.
    Identical duplicates never add members or visits.
    """
    values, conflicts = {}, set()
    stats = dict(input_rows=0, padding_rows=0, invalid_rows=0,
                 invalid_detection_rows=0, duplicate_rows=0,
                 conflicting_frames=0, confident_unique_frames=0)
    for row in (() if raw is None else raw):
        stats['input_rows'] += 1
        if not isinstance(row, dict):
            stats['invalid_rows'] += 1
            continue
        if row.get('center_is_padding'):
            stats['padding_rows'] += 1
            continue
        frame, detection = row.get('observed_frame_id'), row.get('detection')
        if not _frame(frame) or frame >= count:
            stats['invalid_rows'] += 1
            continue
        if isinstance(detection, dict) and all(_finite(detection.get(key)) for key in ('x', 'y', 'conf')):
            value = detection['x'], detection['y'], detection['conf']
        else:
            value = None
            stats['invalid_detection_rows'] += 1
        if frame in values:
            stats['duplicate_rows'] += 1
            if values[frame] != value:
                conflicts.add(frame)
        else:
            values[frame] = value
    observed = {frame: value for frame, value in values.items()
                if frame not in conflicts and value is not None and value[2] >= CONFIG['confidence']}
    stats['conflicting_frames'] = len(conflicts)
    stats['confident_unique_frames'] = len(observed)
    return observed, conflicts, stats


def _component(points, seed):
    """Original grid component, bounded by max_window_observations upstream."""
    radius = CONFIG['link_radius_px']
    cells, buckets = [], {}
    for index, (x, y) in enumerate(points):
        cell = math.floor(x / radius), math.floor(y / radius)
        cells.append(cell)
        buckets.setdefault(cell, []).append(index)
    visited, stack = {seed}, [seed]
    while stack:
        index = stack.pop()
        x, y = points[index]
        cx, cy = cells[index]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for other in buckets.get((cx + dx, cy + dy), ()):
                    if other not in visited and math.hypot(points[other][0] - x, points[other][1] - y) <= radius:
                        visited.add(other)
                        stack.append(other)
    return sorted(visited)


def _visits(group, local_frames):
    """Confirm a return only when an eligible observation was outside the group.

    group indexes the sorted local eligible observations. Between consecutive
    group members, every intervening local observation is necessarily outside
    the complete spatial connected component. Missing/low-confidence frames
    are absent from local_frames and cannot establish a departure.
    """
    old_visits = confirmed_visits = 1
    away_transitions, gap_only_transitions = [], []
    for before, after in zip(group, group[1:]):
        left, right = local_frames[before], local_frames[after]
        if right > left + 1:
            old_visits += 1
        away = local_frames[before + 1:after]
        if away:
            confirmed_visits += 1
            away_transitions.append(dict(before_member_frame=left, after_member_frame=right,
                                         qualifying_away_frames=away))
        elif right > left + 1:
            gap_only_transitions.append(dict(before_member_frame=left, after_member_frame=right))
    return old_visits, confirmed_visits, away_transitions, gap_only_transitions


def _keep_all(original, report, reason):
    report.update(reason=reason, decisions=[dict(event=event, kept=True, reason=reason) for event in original])
    return original, report


def apply_filter(events, raw, *, width, height, pts):
    """Return retained original events and auditable deletion/keep decisions.

    pts must contain the entire, strictly increasing native timestamp sequence.
    Unusable clock/geometry makes the whole call neutral. Malformed individual
    observations are ignored; conflicting duplicates cannot support a deletion.
    The caller retains responsibility for the complete-video PTS identity and
    mapping detector input centers to original observed_frame_id exactly once.
    """
    original = [dict(event) for event in events]
    report = dict(version='static_pts_v001', config=dict(CONFIG), deleted=[], decisions=[],
                  clock='complete_native_pts_identity', frame_offset_applied=0,
                  visit_definition='a_qualifying_observation_outside_component_between_member_observations',
                  combined_changes=['native_pts_windows_and_span', 'confirmed_away_visits'],
                  coordinate_changes=False, adds_events=False, preserves_event_order=True,
                  new_gpu_forwards=0, time_comparison_epsilon_seconds=TIME_EPSILON_SECONDS)
    if not original:
        report['reason'] = 'no_events'
        return [], report
    if not all(_finite(value) and value > 0 for value in (width, height)):
        return _keep_all(original, report, 'unknown_geometry')
    scale_x, scale_y = CONFIG['reference_width'] / width, CONFIG['reference_height'] / height
    if not _finite(scale_x) or not _finite(scale_y):
        return _keep_all(original, report, 'unknown_geometry')
    times, clock_reason = _native_times(pts)
    if clock_reason:
        return _keep_all(original, report, clock_reason)
    report['native_pts_count'] = len(times)
    observed, conflicts, stats = _observations(raw, len(times))
    coordinates = {frame: (value[0] * scale_x, value[1] * scale_y) for frame, value in observed.items()}
    invalid_scaled = {frame for frame, value in coordinates.items() if not all(_finite(x) for x in value)}
    coordinates = {frame: point for frame, point in coordinates.items() if frame not in invalid_scaled}
    stats['invalid_scaled_coordinate_frames'] = len(invalid_scaled)
    stats['eligible_scaled_frames'] = len(coordinates)
    report['observation_stats'] = stats
    frames = sorted(coordinates)
    observation_times = [times[frame] for frame in frames]
    final = []
    for event in original:
        decision = dict(event=event, kept=True)
        frame = event.get('frame_id')
        if not _frame(frame) or frame >= len(times):
            decision['reason'] = 'invalid_or_unmapped_event_frame'
        elif not all(_finite(event.get(key)) for key in ('x', 'y')):
            decision['reason'] = 'unknown_event_coordinates'
        elif frame in conflicts:
            decision['reason'] = 'conflicting_event_observation'
        elif frame not in coordinates:
            decision['reason'] = 'missing_event_observation'
        else:
            event_point = event['x'] * scale_x, event['y'] * scale_y
            point = coordinates[frame]
            if not all(_finite(value) for value in event_point):
                decision['reason'] = 'unknown_event_coordinates'
            elif max(abs(event_point[0] - point[0]), abs(event_point[1] - point[1])) > CONFIG['coordinate_tolerance_px']:
                decision['reason'] = 'event_is_not_raw_observation'
            else:
                center_time = times[frame]
                start = center_time - CONFIG['window_side_sec']
                end = center_time + CONFIG['window_side_sec']
                left = bisect.bisect_left(observation_times, start - TIME_EPSILON_SECONDS)
                right = bisect.bisect_right(observation_times, end + TIME_EPSILON_SECONDS)
                decision.update(event_native_pts=center_time, window_pts_interval=[start, end],
                                window_observation_count=right - left)
                if right - left > CONFIG['max_window_observations']:
                    decision['reason'] = 'window_observation_limit'
                elif right - left < CONFIG['minimum_members']:
                    decision['reason'] = 'insufficient_window_observations'
                else:
                    local_frames = frames[left:right]
                    points = [coordinates[value] for value in local_frames]
                    group = _component(points, bisect.bisect_left(local_frames, frame))
                    members = [local_frames[index] for index in group]
                    center = [sum(points[index][axis] for index in group) / len(group) for axis in (0, 1)]
                    maximum_radius = max(math.hypot(points[index][0] - center[0], points[index][1] - center[1]) for index in group)
                    old_visits, visits, away, gaps = _visits(group, local_frames)
                    span = times[members[-1]] - times[members[0]]
                    decision.update(member_count=len(members), old_frame_gap_visits=old_visits,
                                    confirmed_away_visits=visits, visit_count=visits,
                                    qualifying_away_transitions=away, gap_only_transitions=gaps,
                                    span_sec=span, member_pts_interval=[times[members[0]], times[members[-1]]],
                                    max_centroid_radius_px=maximum_radius, member_frames=members,
                                    centroid_reference_px=center)
                    if len(members) < CONFIG['minimum_members']:
                        decision['reason'] = 'insufficient_component_members'
                    elif maximum_radius > CONFIG['max_centroid_radius_px']:
                        decision['reason'] = 'noncompact_component'
                    elif visits < CONFIG['minimum_visits']:
                        decision['reason'] = 'insufficient_confirmed_away_visits'
                    elif span + TIME_EPSILON_SECONDS < CONFIG['minimum_span_sec']:
                        decision['reason'] = 'insufficient_time_span'
                    else:
                        decision.update(kept=False, reason='compact_repeated_observation_with_confirmed_away')
        report['decisions'].append(decision)
        if decision['kept']:
            final.append(event)
        else:
            report['deleted'].append(decision)
    return final, report
