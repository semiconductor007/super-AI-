"""Fixed impulse candidate with optional independent pre/post support veto."""
import numpy as np
from participant.bounce_events import BounceConfig,_remove_isolated,_segments,_slope


def detect_events(trajectory,bounds=None,mode='independent_sides',candidate_filter=None):
    if mode not in ('baseline','independent_sides','independent_wrists'):
        raise ValueError('Unknown contact mode')
    cfg=BounceConfig()
    a=np.asarray(trajectory,dtype=float)
    if a.ndim!=2 or a.shape[1] not in (4,5):
        raise ValueError('Expected N x 4/5 trajectory')
    if a.shape[1]==4:a=np.column_stack((a,np.ones(len(a))))
    a=a[np.argsort(a[:,0],kind='stable')]
    a=a[np.isfinite(a).all(1)&(a[:,3]>=cfg.min_confidence)&(a[:,4]>0)]
    a,removed=_remove_isolated(a,cfg)
    segments,filled=_segments(a,cfg)
    candidates=[];outside=0;unsupported=0;checked=0;fallback=0
    for segment in segments:
        w=cfg.window
        for i in range(w,len(segment)-w):
            point=segment[i]
            before,after=segment[i-w:i+1],segment[i:i+w+1]
            if not point[5] or before[:-1,5].sum()==0 or after[1:,5].sum()==0:continue
            incoming,outgoing=_slope(before),_slope(after)
            product=np.linalg.norm(incoming)*np.linalg.norm(outgoing)
            if product<=1e-8:continue
            turn=float(np.degrees(np.arccos(np.clip(np.dot(incoming,outgoing)/product,-1,1))))
            impulse=float(incoming[1]-outgoing[1])
            if impulse<cfg.min_y_velocity_change or turn<cfg.min_turn_degrees:continue
            if bounds is not None and not (bounds[0]<=point[1]<=bounds[2] and bounds[1]<=point[2]<=bounds[3]):
                outside+=1;continue
            if mode in ('independent_sides','independent_wrists'):
                # The suspected contact sample participates in neither fit.
                # Reuse thresholds; no public-label-specific parameter fitting.
                k=3
                if i>=k and i+k<len(segment):
                    pre=segment[i-k:i];post=segment[i+1:i+k+1]
                    if pre[:,5].sum()>=2 and post[:,5].sum()>=2:
                        checked+=1
                        vi,vo=_slope(pre),_slope(post)
                        norm=np.linalg.norm(vi)*np.linalg.norm(vo)
                        angle=float(np.degrees(np.arccos(np.clip(np.dot(vi,vo)/norm,-1,1)))) if norm>1e-8 else 0.
                        if vi[1]-vo[1]<cfg.min_y_velocity_change or angle<cfg.min_turn_degrees:
                            unsupported+=1;continue
                    else:fallback+=1
                else:fallback+=1
            confidence=float(np.clip(np.mean(np.r_[before[:,3],after[1:,3]]),0,1))
            score=float(.45*confidence+.25*min(turn/60,1)+.30*min(impulse/(4*cfg.min_y_velocity_change),1))
            candidates.append(dict(frame_id=int(point[0]),x=float(point[1]),y=float(point[2]),score=score))
    filter_diagnostic={}
    if candidate_filter is not None:
        candidates,filter_diagnostic=candidate_filter(candidates)
    events=[]
    for c in sorted(candidates,key=lambda p:(-p['score'],p['frame_id'])):
        if all(abs(c['frame_id']-e['frame_id'])>=cfg.min_gap for e in events):events.append(c)
    events.sort(key=lambda e:e['frame_id'])
    return events,dict(method=mode,rejected_outside_table=outside,
                       independent_checks=checked,rejected_independent_support=unsupported,
                       independent_support_fallbacks=fallback,candidates=len(candidates),events=len(events),
                       removed_outlier_frames=removed,interpolated_frames=filled,
                       candidate_filter=filter_diagnostic)
