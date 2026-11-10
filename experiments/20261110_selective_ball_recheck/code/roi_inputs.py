"""Replace observed evidence while retaining the frozen CHANNEL proposal support."""
from copy import deepcopy
import math


def update_inputs(video, observations, prepared, edits):
    """Update an isolated candidate view; originals, P1 and gap inputs stay intact.

    prepared is (dense_inputs, sparse_parent_rows, sparse_windows). Existing
    windows keep their members; a newly reliable center gets singleton support.
    This diagnostic permits explicitly selected reliable-point replacement,
    unlike the original temporal-channel fallback's preserve-reliable rule.
    """
    from participant.channel_adaptation_v001.inputs import _features
    from participant.dense_context_v001.candidates import DENSE_SOURCE

    inputs, parents, sparse = prepared
    if not edits:
        return prepared, dict(changed_frames=[], added_frames=[])
    pool, _, _, windows, diagnostics = inputs
    old_rows = {r['native_frame']: r for r in observations if not r['center_is_padding']}
    replacements = {}
    for frame, detection in edits.items():
        if frame not in old_rows or not isinstance(frame, int):
            raise ValueError('No original native observation row for edit')
        if set(detection) != {'x', 'y', 'conf'} or not all(math.isfinite(v) for v in detection.values()):
            raise ValueError('Expected a finite decoded point')
        if not (0 <= detection['x'] < video['width'] and 0 <= detection['y'] < video['height']
                and .75 <= detection['conf'] <= 1):
            raise ValueError('Replacement must be reliable and inside native image')
        if detection != old_rows[frame]['detection']:
            replacements[frame] = dict(detection)
    if not replacements:
        return prepared, dict(changed_frames=[], added_frames=[])
    updated = [dict(row, detection=replacements[row['native_frame']])
               if row['native_frame'] in replacements else row for row in observations]
    new_pool, old_frames = deepcopy(pool), {r['native_frame'] for r in pool}
    for candidate in new_pool:
        frame = candidate['native_frame']
        if frame in replacements:
            candidate['center_observation'] = dict(input_frame=old_rows[frame]['input_frame'], **replacements[frame])
    added = sorted(set(replacements) - old_frames)
    for frame in added:
        new_pool.append(dict(candidate_id=f"{video['clip_id']}:{frame}", video_id=video['clip_id'],
            native_frame=frame, native_pts_seconds=video['pts_seconds'][frame],
            width=video['width'], height=video['height'],
            center_observation=dict(input_frame=old_rows[frame]['input_frame'], **replacements[frame]),
            sources=[DENSE_SOURCE], source_evidence={DENSE_SOURCE: dict(
                nomination='New reliable center from fixed ROI probe', confidence_minimum=.75)},
            support_anchor_frames=[], availability=dict(phase='complete_trajectory_replay',
                                                       online_release_established=False)))
    new_pool.sort(key=lambda r: r['native_frame'])
    by_frame = {row['native_frame']: i for i, row in enumerate(new_pool)}
    remap = {i: by_frame[row['native_frame']] for i, row in enumerate(pool)}
    mapped = {w['center_frame']: dict(w, window_index=remap[w['window_index']],
        center_row_index=remap[w['center_row_index']], member_rows=[remap[i] for i in w['member_rows']])
        for w in windows}
    for frame in added:
        i, pts = by_frame[frame], video['pts_seconds'][frame]
        mapped[frame] = dict(window_index=i, window_id=f"{video['clip_id']}:w{frame}",
            video_id=video['clip_id'], center_row_index=i, center_frame=frame,
            start_time=pts, end_time=pts, member_rows=[i], segment_id=-(frame+1))
    new_windows = [mapped[row['native_frame']] for row in new_pool]
    sequence, summary = _features(video, updated, new_pool)
    result = ((new_pool, sequence, summary, new_windows, deepcopy(diagnostics)),
              [remap[i] for i in parents], deepcopy(sparse))
    return result, dict(changed_frames=sorted(replacements), added_frames=added,
                       original_support_preserved=True, gap_observation_basis='original')
