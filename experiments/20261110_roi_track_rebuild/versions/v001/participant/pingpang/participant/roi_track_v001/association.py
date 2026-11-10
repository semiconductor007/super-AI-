"""Frozen short-gap component association. No labels, fits or event scores."""
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

CONFIG = dict(confidence=.75, maximum_gap_seconds=.240,
              side_support_seconds=.080, maximum_native_step_seconds=.080,
              position_tolerance_over_height=.010, minimum_distinct_windows=2,
              maximum_components=5)
EPS = 1e-9


def _distance(a, b):
    return math.hypot(a['x'] - b['x'], a['y'] - b['y'])


def _point(value):
    return {k: float(value[k]) for k in ('x', 'y', 'conf')}


def _clusters(samples, tolerance):
    """Complete-link clusters; no chaining and no synthetic average coordinate."""
    clusters = []
    for sample in sorted(samples, key=lambda s: (-s['point']['conf'], s['window'],
                                                s['channel'], s['component_id'])):
        compatible = [c for c in clusters if all(
            _distance(sample['point'], old['point']) <= tolerance + EPS for old in c)]
        if compatible:
            compatible[0].append(sample)
        else:
            clusters.append([sample])
    result = []
    for cluster in clusters:
        windows = sorted({s['window'] for s in cluster})
        if len(windows) >= CONFIG['minimum_distinct_windows']:
            result.append(dict(point=dict(cluster[0]['point']), windows=windows,
                               component_observations=len(cluster)))
    return result


def solve_segment(segment, windows, height):
    """Windows use {center_frame, frames, channels}; return only measured edits.

    Both endpoints stay fixed. Adjacent edges constrain speed magnitude only;
    there is no direction, acceleration, bounce-shape or cooldown constraint.
    More than one complete component path is an abstention, not a score search.
    """
    left, right = segment['left_frame'], segment['right_frame']
    frames = list(range(left, right + 1))
    pts = segment['pts_seconds']
    receipt = dict(segment_id=segment['segment_id'], video_id=segment['video_id'],
                   accepted=False, edits={}, reason=None)

    def reject(reason, **extra):
        return dict(receipt, reason=reason, **extra)

    if (frames[1:-1] != segment['weak_frames'] or len(pts) != len(frames)
            or any(not math.isfinite(t) for t in pts)
            or any(b <= a for a, b in zip(pts, pts[1:]))):
        raise ValueError('Invalid short-segment native clock/support')
    if pts[-1] - pts[0] > CONFIG['maximum_gap_seconds'] + EPS:
        return reject('gap_too_long')
    if any(b-a > CONFIG['maximum_native_step_seconds'] + EPS for a,b in zip(pts,pts[1:])):
        return reject('native_time_discontinuity')
    tolerance = CONFIG['position_tolerance_over_height'] * height
    sides, anchors = segment['side_support'], segment['anchors']
    speed = []
    for side, frame, timestamp in (('left', left, pts[0]), ('right', right, pts[-1])):
        anchor, support = anchors[side], sides[side]
        if anchor['frame'] != frame or abs(anchor['pts_seconds']-timestamp) > EPS:
            raise ValueError('Anchor identity differs from segment clock')
        dt = abs(anchor['pts_seconds']-support['pts_seconds'])
        if not 0 < dt <= CONFIG['side_support_seconds'] + EPS:
            return reject('missing_bounded_side_support')
        if min(anchor['detection']['conf'], support['detection']['conf']) < CONFIG['confidence']:
            return reject('unreliable_side_support')
        speed.append(_distance(anchor['detection'],support['detection']) / dt)
    speed.append(_distance(anchors['left']['detection'],anchors['right']['detection'])/(pts[-1]-pts[0]))
    speed_bound = max(speed)
    by_center = {row['center_frame']: row for row in windows}
    if len(by_center) != len(windows) or set(by_center) != set(frames):
        raise ValueError('Expected exactly one real triplet per segment center')
    samples = defaultdict(list)
    for center in frames:
        row = by_center[center]
        if row['frames'] != [center-1, center, center+1] or row['video_id'] != segment['video_id']:
            raise ValueError('Window/video/native-frame mismatch')
        if len(row['channels']) != 3:
            raise ValueError('Expected all three actual output channels')
        for channel in row['channels']:
            c, frame = channel['channel'], channel['native_frame']
            if c not in (0, 1, 2) or frame != center+c-1:
                raise ValueError('Output channel is not its real native frame')
            if frame not in frames:
                continue
            if abs(channel['pts_seconds']-pts[frame-left]) > EPS:
                raise ValueError('Output channel/native PTS mismatch')
            if (channel.get('components_truncated', False)
                    or channel.get('component_count',len(channel['components'])) > len(channel['components'])):
                return reject('component_list_truncated')
            if (len(channel['components']) > CONFIG['maximum_components']
                    and not channel.get('components_complete',False)):
                raise ValueError('Unexpected component count')
            for component in channel['components']:
                point = _point(component)
                if not all(math.isfinite(v) for v in point.values()):
                    raise ValueError('Nonfinite measured component')
                if not (0 <= point['x'] < segment['width'] and 0 <= point['y'] < height
                        and 0 <= point['conf'] <= 1):
                    raise ValueError('Measured component outside image or confidence range')
                if point['conf'] >= CONFIG['confidence']:
                    samples[frame].append(dict(point=point, window=center, channel=c,
                                               component_id=component['component_id']))
    nodes = [_clusters(samples[f], tolerance) for f in frames]
    counts = [len(n) for n in nodes]
    for index, side in ((0,'left'),(-1,'right')):
        match = [n for n in nodes[index] if _distance(n['point'],anchors[side]['detection']) <= tolerance+EPS]
        if len(match) != 1:
            return reject('endpoint_not_uniquely_reconfirmed', component_nodes=counts)
        nodes[index] = [dict(match[0], point=_point(anchors[side]['detection']))]
    if any(not layer for layer in nodes):
        return reject('missing_consensus_frame', component_nodes=counts)
    # Count complete paths, saturating at two; keep a predecessor only when unique.
    ways, paths = [1], [[0]]
    for i in range(1,len(nodes)):
        bound = speed_bound*(pts[i]-pts[i-1])+tolerance
        next_ways, next_paths = [], []
        for node in nodes[i]:
            previous = [j for j,p in enumerate(nodes[i-1]) if ways[j]
                        and _distance(p['point'],node['point']) <= bound+EPS]
            count = min(2,sum(ways[j] for j in previous))
            next_ways.append(count)
            next_paths.append(paths[previous[0]]+[len(next_ways)-1] if count == 1 else None)
        ways,paths = next_ways,next_paths
    if ways[0] != 1:
        return reject('no_complete_path' if not ways[0] else 'ambiguous_complete_paths',
                      component_nodes=counts, speed_bound_px_per_second=speed_bound)
    selected = [nodes[i][j] for i,j in enumerate(paths[0])]
    return dict(receipt, accepted=True, reason='unique_endpoint_anchored_path',
                edits={f:dict(selected[i]['point']) for i,f in enumerate(frames) if left<f<right},
                component_nodes=counts, speed_bound_px_per_second=speed_bound,
                selected=[dict(native_frame=f, **node) for f,node in zip(frames,selected)])


def collect_edits(plan, results, arm='roi'):
    if arm not in ('roi','full'):
        raise ValueError('Expected roi or full component view')
    indexed = {row['case_id']:row for row in results}
    if len(indexed) != len(results):
        raise ValueError('Duplicate result case')
    cases = {row['case_id']:row for row in plan['cases'] if row['kind']=='roi_track'}
    windows = defaultdict(list)
    for case_id,case in cases.items():
        row=indexed[case_id]
        for key in ('video_id','segment_id','center_frame','frames','crop_xyxy'):
            if row[key] != case[key]:
                raise ValueError('Sealed case identity differs: '+key)
        windows[case['segment_id']].append(dict(video_id=row['video_id'],
            center_frame=row['center_frame'],frames=row['frames'],channels=row['arms'][arm]['channels']))
    edits, reports = defaultdict(dict), []
    for segment in plan['segments']:
        report=solve_segment(segment,windows[segment['segment_id']],segment['height'])
        reports.append(report)
        for frame,point in report['edits'].items():
            if frame in edits[segment['video_id']]:
                raise ValueError('Two segments edit one native frame')
            edits[segment['video_id']][frame]=point
    return dict(edits_by_video=dict(edits),segment_reports=reports,counts=dict(
        segments=len(reports),accepted_segments=sum(r['accepted'] for r in reports),
        edited_frames=sum(len(v) for v in edits.values()),reasons=dict(Counter(r['reason'] for r in reports))))


def full_results_from_cache(plan, window_channels_path):
    """Reuse the sealed old full-image components; input f means center f-1."""
    cases=[c for c in plan['cases'] if c['kind']=='roi_track']
    wanted={(c['video_id'],c['center_frame']+1) for c in cases}
    captured={}
    with Path(window_channels_path).open(encoding='utf-8-sig') as stream:
        for line in stream:
            row=json.loads(line);key=(row['video_id'],row['input_frame'])
            if key in wanted:
                if key in captured:
                    raise ValueError('Duplicate old full-image input window')
                captured[key]=row
    if set(captured)!=wanted:
        raise ValueError('Old full-image component cache lacks a required window')
    result=[]
    for case in cases:
        old=captured[case['video_id'],case['center_frame']+1]
        channels=[]
        for channel in old['channels']:
            if channel['is_padding'] or channel['input_window_padding_frames']:
                raise ValueError('Cannot reuse padded full-image window')
            # This old producer stored decode(...)[components] without a top-k
            # slice (including six/seven-component rows). Preserve all of them.
            count=channel.get('component_count',len(channel['components']))
            truncated=channel.get('components_truncated',False) or count>len(channel['components'])
            channels.append(dict(channel,pts_seconds=channel['native_pts_seconds'],
                component_count=count,components_truncated=truncated,components_complete=not truncated))
        result.append(dict(case,arms={'full':dict(channels=channels)}))
    return result
