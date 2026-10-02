"""Fixed impulse ablation with table bounds applied before temporal NMS."""
import numpy as np
from participant.bounce_events import BounceConfig, _remove_isolated, _segments, _slope

def detect_impulses(trajectory, bounds=None):
    cfg = BounceConfig()
    a = np.asarray(trajectory, dtype=float)
    if a.shape[1] == 4:
        a = np.column_stack((a, np.ones(len(a))))
    a = a[np.argsort(a[:, 0], kind="stable")]
    a = a[np.isfinite(a).all(1) & (a[:,3] >= cfg.min_confidence) & (a[:,4] > 0)]
    a, removed = _remove_isolated(a, cfg)
    segments, filled = _segments(a, cfg)
    candidates = []
    rejected = 0
    for segment in segments:
        w = cfg.window
        for i in range(w, len(segment)-w):
            point = segment[i]
            before, after = segment[i-w:i+1], segment[i:i+w+1]
            if not point[5] or before[:-1,5].sum()==0 or after[1:,5].sum()==0:
                continue
            incoming, outgoing = _slope(before), _slope(after)
            product = np.linalg.norm(incoming)*np.linalg.norm(outgoing)
            if product <= 1e-8:
                continue
            turn = float(np.degrees(np.arccos(np.clip(np.dot(incoming,outgoing)/product,-1,1))))
            upward_impulse = float(incoming[1]-outgoing[1])
            if upward_impulse < cfg.min_y_velocity_change or turn < cfg.min_turn_degrees:
                continue
            confidence = float(np.clip(np.mean(np.r_[before[:,3],after[1:,3]]),0,1))
            score = float(.45*confidence + .25*min(turn/60,1) + .30*min(upward_impulse/(4*cfg.min_y_velocity_change),1))
            if bounds is not None and not (bounds[0]<=point[1]<=bounds[2] and bounds[1]<=point[2]<=bounds[3]):
                rejected += 1
                continue
            candidates.append(dict(frame_id=int(point[0]),x=float(point[1]),y=float(point[2]),score=score))
    events = []
    for c in sorted(candidates,key=lambda p:(-p["score"],p["frame_id"])):
        if all(abs(c["frame_id"]-e["frame_id"])>=cfg.min_gap for e in events):
            events.append(c)
    events.sort(key=lambda e:e["frame_id"])
    return events, dict(method="impulse_with_table_bounds",rejected_outside_table=rejected,candidates=len(candidates),events=len(events),
                        removed_outlier_frames=removed,interpolated_frames=filled)

