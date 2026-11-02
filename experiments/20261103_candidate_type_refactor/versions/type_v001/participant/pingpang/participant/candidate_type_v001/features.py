"""Native-time, observation-only 45-dimensional candidate features.

Public interface:
    extract_candidate(observations, center_native_frame, pts_seconds, width, height)

observations is an iterable of dictionaries containing frame_id, x, y, conf.
frame_id already identifies the native observation; this module applies no
offset. Optional pts must agree with pts_seconds[frame_id]. Padding must be
removed by the caller. Other dictionary fields are ignored, never features.

Each qualified unique observation goes to one nearest physical-time slot,
then each slot selects one nearest observation. Missing slots are all zero.
No interpolation, assumed FPS, labels, parent flags, sources or model calls.
"""
from __future__ import annotations

import math


SCHEMA = 'native_candidate_slot45_v001'
TARGET_OFFSETS_SECONDS = (-.16, -.12, -.08, -.04, 0.0, .04, .08, .12, .16)
PER_SLOT_CHANNELS = ('valid', 'actual_dt_div_0.16', 'relative_x_div_width',
                     'relative_y_div_height', 'confidence')
FEATURE_NAMES = tuple(f'slot_{slot:02d}_{channel}' for slot in range(9) for channel in PER_SLOT_CHANNELS)
FEATURE_DIM = 45
CENTER_SLOT = 4
MAXIMUM_SLOT_DISTANCE_SECONDS = .02
OBSERVATION_CONFIDENCE_MINIMUM = .75
TIME_SCALE_SECONDS = .16
# Numerical stability for floating midpoint ties and inclusive distance bounds;
# this is not an adjustable context window or a fitted threshold.
TIME_EPSILON_SECONDS = 1e-12


def _finite(value):
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except (OverflowError, ValueError):
        return False


def _frame(value):
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _slots(center_time=None):
    return [dict(slot_index=index, target_offset_seconds=offset,
                 target_pts_seconds=None if center_time is None else center_time + offset,
                 native_frame=None, pts=None, valid=False, actual_dt_seconds=None,
                 assignment_distance_seconds=None)
            for index, offset in enumerate(TARGET_OFFSETS_SECONDS)]


def _result(reason, center_native_frame, *, slots=None, features=None, evidence=None, eligible=False):
    details = dict(schema=SCHEMA, frame_offset_applied=0,
                   center_native_frame=center_native_frame if _frame(center_native_frame) else None,
                   time_comparison_epsilon_seconds=TIME_EPSILON_SECONDS)
    if evidence:
        details.update(evidence)
    return dict(features=[0.0] * FEATURE_DIM if features is None else features,
                eligible=bool(eligible), reason=reason, slots=_slots() if slots is None else slots,
                evidence=details)


def _nearest_slot(delta):
    best_index, best_distance = None, math.inf
    for index, offset in enumerate(TARGET_OFFSETS_SECONDS):
        distance = abs(delta - offset)
        # Ascending slot order implements earlier-slot ties, including floating
        # representations of exact physical midpoints such as +0.10 seconds.
        if distance < best_distance - TIME_EPSILON_SECONDS:
            best_index, best_distance = index, distance
    return best_index, best_distance


def extract_candidate(observations, center_native_frame, pts_seconds, width, height):
    """Extract finite features and audit evidence; invalid context is ineligible.

    Missing exact center makes all slots zero. If a valid exact center exists
    but a side is absent, observed slots remain auditable while eligible=False.
    Conflicting duplicate observations are excluded, identical ones deduped.
    Invalid whole-clock/dimension/PTS identity returns a neutral all-zero vector.
    Caller must keep an ineligible original event during inference.
    """
    if not all(_finite(value) and value > 0 for value in (width, height)):
        return _result('invalid_dimensions', center_native_frame)
    if not isinstance(pts_seconds, (list, tuple)) or not pts_seconds:
        return _result('missing_native_pts', center_native_frame)
    if not all(_finite(value) for value in pts_seconds):
        return _result('invalid_native_pts_value', center_native_frame)
    times = [float(value) for value in pts_seconds]
    if any(right <= left for left, right in zip(times, times[1:])):
        return _result('nonincreasing_native_pts', center_native_frame)
    if not _frame(center_native_frame) or center_native_frame >= len(times):
        return _result('invalid_center_native_frame', center_native_frame)
    center_time = times[center_native_frame]
    slots = _slots(center_time)
    stats = dict(input_observations=0, invalid_frame_rows=0, invalid_value_rows=0,
                 duplicate_rows=0, conflicting_native_frames=[], qualified_unique_observations=0,
                 below_confidence_observations=0, outside_slot_distance_observations=0,
                 noncenter_observations_assigned_to_center_slot=0)
    values, conflicts = {}, set()
    for row in (() if observations is None else observations):
        stats['input_observations'] += 1
        if not isinstance(row, dict) or not _frame(row.get('frame_id')) or row['frame_id'] >= len(times):
            stats['invalid_frame_rows'] += 1
            continue
        frame = row['frame_id']
        if 'pts' in row and (not _finite(row['pts']) or abs(float(row['pts']) - times[frame]) > TIME_EPSILON_SECONDS):
            return _result('observation_pts_identity_mismatch', center_native_frame,
                           evidence=dict(invalid_observation_frame=frame))
        if all(_finite(row.get(key)) for key in ('x', 'y', 'conf')):
            value = float(row['x']), float(row['y']), float(row['conf'])
        else:
            value = None
            stats['invalid_value_rows'] += 1
        if frame in values:
            stats['duplicate_rows'] += 1
            if values[frame] != value:
                conflicts.add(frame)
        else:
            values[frame] = value
    stats['conflicting_native_frames'] = sorted(conflicts)
    stats['below_confidence_observations'] = sum(value is not None and value[2] < OBSERVATION_CONFIDENCE_MINIMUM
                                                for frame, value in values.items() if frame not in conflicts)
    qualified = {frame: value for frame, value in values.items()
                 if frame not in conflicts and value is not None and value[2] >= OBSERVATION_CONFIDENCE_MINIMUM}
    stats['qualified_unique_observations'] = len(qualified)
    if center_native_frame not in qualified:
        reason = 'conflicting_exact_center' if center_native_frame in conflicts else 'missing_valid_exact_center'
        return _result(reason, center_native_frame, slots=slots, evidence=stats)
    center_x, center_y, _ = qualified[center_native_frame]
    selected = {}
    for frame in sorted(qualified):
        delta = times[frame] - center_time
        slot, distance = _nearest_slot(delta)
        if distance > MAXIMUM_SLOT_DISTANCE_SECONDS + TIME_EPSILON_SECONDS:
            stats['outside_slot_distance_observations'] += 1
            continue
        if slot == CENTER_SLOT and frame != center_native_frame:
            # Do not redistribute this observation: its unique nearest slot is
            # reserved for the original exact center under the frozen contract.
            stats['noncenter_observations_assigned_to_center_slot'] += 1
            continue
        previous = selected.get(slot)
        if (previous is None or distance < previous[1] - TIME_EPSILON_SECONDS
                or (abs(distance - previous[1]) <= TIME_EPSILON_SECONDS and frame < previous[0])):
            selected[slot] = frame, distance
    if selected.get(CENTER_SLOT, (None,))[0] != center_native_frame:
        return _result('exact_center_assignment_failed', center_native_frame, evidence=stats)
    features = [0.0] * FEATURE_DIM
    for slot_index, (frame, distance) in selected.items():
        x, y, confidence = qualified[frame]
        delta = times[frame] - center_time
        channels = [1.0, delta / TIME_SCALE_SECONDS,
                    (x - center_x) / width, (y - center_y) / height, confidence]
        if not all(_finite(value) for value in channels):
            return _result('nonfinite_feature_arithmetic', center_native_frame, evidence=stats)
        offset = slot_index * len(PER_SLOT_CHANNELS)
        features[offset:offset + len(PER_SLOT_CHANNELS)] = channels
        slots[slot_index].update(native_frame=frame, pts=times[frame], valid=True,
                                 actual_dt_seconds=delta, assignment_distance_seconds=distance)
    chosen_frames = [slot['native_frame'] for slot in slots if slot['valid']]
    if len(chosen_frames) != len(set(chosen_frames)):
        raise AssertionError('One observation was assigned to more than one slot')
    left = [slot for slot in slots if slot['valid'] and slot['pts'] < center_time]
    right = [slot for slot in slots if slot['valid'] and slot['pts'] > center_time]
    eligible = bool(left and right)
    reason = ('ok' if eligible else 'missing_both_sides' if not left and not right
              else 'missing_left_context' if not left else 'missing_right_context')
    stats.update(selected_native_frames=chosen_frames, selected_actual_times=[slot['pts'] for slot in slots if slot['valid']],
                 valid_slots=len(chosen_frames), earlier_valid_slots=len(left), later_valid_slots=len(right),
                 exact_center_pts=center_time, missing_slot_indices=[index for index, slot in enumerate(slots) if not slot['valid']])
    return _result(reason, center_native_frame, slots=slots, features=features, evidence=stats, eligible=eligible)
