"""Expose the existing final ch2 point without faking a delayed ch1 input."""
from copy import deepcopy
import math
import numpy as np


def add_tail(video, augmented, native_rows, prepared):
    from participant.channel_adaptation_v001.inputs import _features
    from participant.dense_context_v001.candidates import DENSE_SOURCE

    frame = video['frame_count'] - 1
    records = [r for r in native_rows if r['native_frame'] == frame]
    if len(records) != 1:
        raise ValueError('Missing or duplicate final native-channel record')
    record = records[0]
    samples = record['samples']
    if len(samples) != 1 or samples[0]['channel'] != 2 or samples[0]['input_frame'] != frame:
        raise ValueError('Final evidence must be the actual final-input ch2')
    timestamp = video['pts_seconds'][frame]
    if record['native_pts_seconds'] != timestamp:
        raise ValueError('Final-channel native clock differs')
    point = samples[0]['all_pixel']
    receipt = dict(final_native_frame=frame, ch2_present=point is not None,
                   ch2_confidence=None if point is None else point['conf'], added=False,
                   changed_existing_feature_frames=[], original_context_support_preserved=True)
    if point is None or point['conf'] < 0.75:
        return prepared, receipt
    point = {k: point[k] for k in ('x','y','conf')}
    if (not all(math.isfinite(v) for v in point.values()) or not 0 <= point['x'] < video['width']
            or not 0 <= point['y'] < video['height'] or not .75 <= point['conf'] <= 1):
        raise ValueError('Invalid recorded final-channel point')
    pool, sequence, summary, windows, diagnostics = prepared['inputs']
    if any(c['native_frame'] >= frame for c in pool):
        raise ValueError('Original candidate pool unexpectedly includes the final frame')
    tail = dict(video_id=video['clip_id'], input_frame=frame, input_pts_seconds=timestamp,
                width=video['width'], height=video['height'], native_frame=frame,
                native_pts_seconds=timestamp, center_is_padding=False, detection=point,
                temporal_channel=2, actual_input_frame=frame)
    new_pool, new_windows = deepcopy(pool), deepcopy(windows)
    index = len(pool)
    new_pool.append(dict(candidate_id=f"{video['clip_id']}:{frame}",video_id=video['clip_id'],
        native_frame=frame,native_pts_seconds=timestamp,width=video['width'],height=video['height'],
        center_observation=dict(input_frame=frame,**point),sources=[DENSE_SOURCE],
        source_evidence={DENSE_SOURCE:dict(nomination='Existing actual final native-frame ch2',
            temporal_channel=2, actual_input_frame=frame, confidence_minimum=.75, original_observation=None)},
        support_anchor_frames=[],availability=dict(phase='complete_trajectory_replay',online_release_established=False)))
    new_windows.append(dict(window_index=index,window_id=f"{video['clip_id']}:w{frame}",
        video_id=video['clip_id'],center_row_index=index,center_frame=frame,start_time=timestamp,
        end_time=timestamp,member_rows=[index],segment_id=-(frame+1)))
    new_sequence,new_summary = _features(video,[*augmented,tail],new_pool)
    changed = np.any(new_sequence[:index] != sequence, axis=(1,2)) | np.any(new_summary[:index] != summary,axis=1)
    receipt.update(added=True,changed_existing_feature_frames=[c['native_frame'] for c,m in zip(pool,changed) if m])
    result = dict(prepared,inputs=(new_pool,new_sequence,new_summary,new_windows,diagnostics))
    assert result['window_rows'] == prepared['window_rows'] and result['window_windows'] == prepared['window_windows']
    assert new_windows[:index] == windows
    return result,receipt
