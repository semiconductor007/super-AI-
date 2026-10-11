"""E03-S event generator on unchanged official detector observations.

No labels, image-angle hints, interpolated points, scene/pose model, or cache
paths are used here. Frame IDs and timestamps belong to observed ball positions.
"""
from dataclasses import asdict, dataclass
import math

TIME_EPS = 1e-9


@dataclass(frozen=True)
class EventConfig:
    variant: str = 'S'
    confidence_threshold: float = 0.75
    velocity_reference_fps: float = 25.0
    change_threshold: float = 3.0
    max_neighbor_gap_sec: float = 0.08
    min_event_gap_frames: int = 10
    peak_relative_tolerance: float = 1e-9

    def __post_init__(self):
        if self.variant != 'S':
            raise ValueError('Only the implemented S variant is accepted')
        numbers = (self.confidence_threshold, self.velocity_reference_fps,
                   self.change_threshold, self.max_neighbor_gap_sec,
                   self.peak_relative_tolerance)
        if any(not math.isfinite(x) for x in numbers):
            raise ValueError('Configuration must be finite')
        if not 0 <= self.confidence_threshold <= 1:
            raise ValueError('Confidence threshold outside [0,1]')
        if min(self.velocity_reference_fps, self.change_threshold,
               self.max_neighbor_gap_sec) <= 0 or self.peak_relative_tolerance < 0:
            raise ValueError('Invalid score/time configuration')
        if not isinstance(self.min_event_gap_frames, int) or self.min_event_gap_frames < 1:
            raise ValueError('Event gap must be a positive integer')

    def to_dict(self):
        return asdict(self)


def _point(row):
    fid = row['frame_id']
    if not isinstance(fid, int) or isinstance(fid, bool) or fid < 0:
        raise ValueError('Observed frame ID must be a nonnegative integer')
    t = float(row['timestamp_sec'])
    if not math.isfinite(t):
        raise ValueError('Observed timestamp must be finite')
    if not row.get('visible', True):
        return dict(frame_id=fid, timestamp_sec=t, visible=False)
    values = tuple(float(row[k]) for k in ('x', 'y', 'confidence'))
    if not all(math.isfinite(v) for v in values) or not 0 <= values[2] <= 1:
        raise ValueError('Visible observation must have finite position and valid confidence')
    return dict(frame_id=fid, timestamp_sec=t, visible=True,
                x=values[0], y=values[1], confidence=values[2])


def generate_events(observations, config=None):
    """Return selected events and full diagnostics; no frame offset is applied."""
    cfg = config or EventConfig()
    rows = [_point(p) for p in observations]
    for a, b in zip(rows, rows[1:]):
        if b['frame_id'] <= a['frame_id'] or b['timestamp_sec'] <= a['timestamp_sec']:
            raise ValueError('Observations must have strictly increasing IDs and times')
    points = [p for p in rows if p['visible'] and p['confidence'] >= cfg.confidence_threshold]
    centers = [None] * len(points)
    for j in range(1, len(points)-1):
        a, p, b = points[j-1:j+2]
        dt_before = p['timestamp_sec']-a['timestamp_sec']
        dt_after = b['timestamp_sec']-p['timestamp_sec']
        support = dict(before_sec=dt_before, after_sec=dt_after)
        if max(dt_before, dt_after) > cfg.max_neighbor_gap_sec+TIME_EPS:
            centers[j] = dict(frame_id=p['frame_id'], score=None, reason='gap_support_unavailable', **support)
            continue
        incoming = [(p[k]-a[k])/(dt_before*cfg.velocity_reference_fps) for k in ('x','y')]
        outgoing = [(b[k]-p[k])/(dt_after*cfg.velocity_reference_fps) for k in ('x','y')]
        delta = [v-u for u,v in zip(incoming,outgoing)]
        score = math.hypot(*delta)
        if not math.isfinite(score):
            raise ValueError('Velocity change is not finite')
        centers[j] = dict(frame_id=p['frame_id'], timestamp_sec=p['timestamp_sec'],
            x=p['x'], y=p['y'], confidence=p['confidence'], score=score,
            support_frame_ids=[a['frame_id'],p['frame_id'],b['frame_id']],
            incoming=incoming,outgoing=outgoing,delta=delta,**support)
    candidates = []
    rejected_peak = 0
    for j, center in enumerate(centers):
        if center is None or center['score'] is None or center['score'] < cfg.change_threshold:
            continue
        scores = []
        for idx in (j-1,j+1):
            other = centers[idx] if 0 <= idx < len(centers) else None
            if other is None or other['score'] is None or abs(
                    points[idx]['timestamp_sec']-points[j]['timestamp_sec']) > cfg.max_neighbor_gap_sec+TIME_EPS:
                scores.append(None)
            else:
                scores.append(other['score'])
        prev_score, next_score = scores
        def tolerance(other):
            return cfg.peak_relative_tolerance*max(1.0,abs(center['score']),abs(other))
        if prev_score is not None and center['score'] <= prev_score+tolerance(prev_score):
            rejected_peak += 1
            continue
        if next_score is not None and center['score'] < next_score-tolerance(next_score):
            rejected_peak += 1
            continue
        candidates.append(dict(center,peak_context_incomplete=None in scores,
                               neighbor_scores=scores))
    selected = []
    suppressed = []
    last_frame = -10000
    for candidate in candidates:
        if candidate['frame_id']-last_frame < cfg.min_event_gap_frames:
            suppressed.append(candidate)
            continue
        selected.append(candidate)
        last_frame = candidate['frame_id']
    return selected, dict(config=cfg.to_dict(),input_rows=len(rows),valid_points=len(points),
        gap_support_unavailable=sum(c is not None and c['score'] is None for c in centers),
        below_threshold=sum(c is not None and c['score'] is not None and c['score'] < cfg.change_threshold for c in centers),
        rejected_peak=rejected_peak,centers=[c for c in centers if c is not None],
        candidates=candidates,suppressed_gap=suppressed,selected=selected,
        incomplete_context_selected=sum(c['peak_context_incomplete'] for c in selected))
