"""Fixed 5-frame quadratic SG ablation; original coordinates always retained."""
import numpy as np
from participant.bounce_events import BounceConfig,_remove_isolated,_segments,_slope


def smooth_y(segment):
    filtered=segment.copy();details=[]
    for i,point in enumerate(segment):
        support=segment[(np.abs(segment[:,0]-point[0])<=2)&(segment[:,5]>0)]
        value=float(point[2]);applied=False
        # A five-original-frame window, never five sparsely spaced detections.
        # Gaps and endpoints use actual times; insufficient support falls back.
        if len(support)>=4 and support[0,0]<point[0]<support[-1,0]:
            t=support[:,0]-point[0]
            design=np.column_stack((np.ones(len(t)),t,t*t))
            coef,_,rank,_=np.linalg.lstsq(design,support[:,2],rcond=None)
            if rank==3:value=float(coef[0]);applied=True
        filtered[i,2]=value
        if point[5]:details.append(dict(frame_id=int(point[0]),raw_y=float(point[2]),filtered_y=value,support=int(len(support)),applied=applied))
    return filtered,details


def quadratic_rank(segment,point,confidence,old_score):
    """BIC-style evidence for a continuous two-sided quadratic with a corner.

    Fits only original samples within +/-4 original frames. The sigmoid is a
    ranking heuristic, not a calibrated probability of table contact.
    """
    local=segment[(np.abs(segment[:,0]-point[0])<=4)&(segment[:,5]>0)]
    t=local[:,0]-point[0]
    detail=dict(frame_id=int(point[0]),original_score=old_score,samples=len(local),applied=False)
    if (t<0).sum()<3 or (t>0).sum()<3:return old_score,detail
    smooth=np.column_stack((np.ones(len(t)),t,t*t))
    left=np.minimum(t,0);right=np.maximum(t,0)
    corner=np.column_stack((np.ones(len(t)),left,right,left*left,right*right))
    cs,_,rs,_=np.linalg.lstsq(smooth,local[:,1:3],rcond=None)
    cc,_,rc,_=np.linalg.lstsq(corner,local[:,1:3],rcond=None)
    if rs!=3 or rc!=5:return old_score,detail
    sse_s=float(np.square(local[:,1:3]-smooth@cs).sum())
    sse_c=float(np.square(local[:,1:3]-corner@cc).sum())
    obs=2*len(local)
    bic_s=obs*np.log(max(sse_s,1e-8)/obs)+6*np.log(obs)
    bic_c=obs*np.log(max(sse_c,1e-8)/obs)+10*np.log(obs)
    evidence=float(1/(1+np.exp(-np.clip((bic_s-bic_c)/obs,-50,50))))
    score=float(.45*confidence+.55*evidence)
    detail.update(applied=True,smooth_sse=sse_s,corner_sse=sse_c,bic_gain=float(bic_s-bic_c),corner_evidence=evidence,rank_score=score)
    return score,detail


def detect_events(trajectory,bounds=None,mode='independent_wrists',candidate_filter=None,post_mode='sg5'):
    if mode not in ('baseline','independent_sides','independent_wrists'):raise ValueError('Unknown contact mode')
    if post_mode not in ('none','sg5','quad_rank'):raise ValueError('Unknown trajectory post mode')
    cfg=BounceConfig();a=np.asarray(trajectory,dtype=float)
    if a.ndim!=2 or a.shape[1] not in (4,5):raise ValueError('Expected N x 4/5 trajectory')
    if a.shape[1]==4:a=np.column_stack((a,np.ones(len(a))))
    a=a[np.argsort(a[:,0],kind='stable')]
    a=a[np.isfinite(a).all(1)&(a[:,3]>=cfg.min_confidence)&(a[:,4]>0)]
    a,removed=_remove_isolated(a,cfg);segments,filled=_segments(a,cfg)
    candidates=[];outside=0;unsupported=0;checked=0;fallback=0;smoothing=[];ranking=[]
    for original in segments:
        if post_mode=='sg5':segment,details=smooth_y(original);smoothing.extend(details)
        else:segment=original
        w=cfg.window
        for i in range(w,len(segment)-w):
            point=segment[i];raw=original[i]
            before,after=segment[i-w:i+1],segment[i:i+w+1]
            if not point[5] or before[:-1,5].sum()==0 or after[1:,5].sum()==0:continue
            incoming,outgoing=_slope(before),_slope(after)
            product=np.linalg.norm(incoming)*np.linalg.norm(outgoing)
            if product<=1e-8:continue
            turn=float(np.degrees(np.arccos(np.clip(np.dot(incoming,outgoing)/product,-1,1))))
            impulse=float(incoming[1]-outgoing[1])
            if impulse<cfg.min_y_velocity_change or turn<cfg.min_turn_degrees:continue
            if bounds is not None and not (bounds[0]<=raw[1]<=bounds[2] and bounds[1]<=raw[2]<=bounds[3]):outside+=1;continue
            if mode in ('independent_sides','independent_wrists'):
                k=3
                if i>=k and i+k<len(segment):
                    pre=segment[i-k:i];post=segment[i+1:i+k+1]
                    if pre[:,5].sum()>=2 and post[:,5].sum()>=2:
                        checked+=1;vi,vo=_slope(pre),_slope(post)
                        norm=np.linalg.norm(vi)*np.linalg.norm(vo)
                        angle=float(np.degrees(np.arccos(np.clip(np.dot(vi,vo)/norm,-1,1)))) if norm>1e-8 else 0.
                        if vi[1]-vo[1]<cfg.min_y_velocity_change or angle<cfg.min_turn_degrees:unsupported+=1;continue
                    else:fallback+=1
                else:fallback+=1
            confidence=float(np.clip(np.mean(np.r_[before[:,3],after[1:,3]]),0,1))
            score=float(.45*confidence+.25*min(turn/60,1)+.30*min(impulse/(4*cfg.min_y_velocity_change),1))
            if post_mode=='quad_rank':score,detail=quadratic_rank(original,raw,confidence,score);ranking.append(detail)
            candidates.append(dict(frame_id=int(raw[0]),x=float(raw[1]),y=float(raw[2]),score=score))
    filter_diagnostic={}
    if candidate_filter is not None:candidates,filter_diagnostic=candidate_filter(candidates)
    events=[]
    for c in sorted(candidates,key=lambda p:(-p['score'],p['frame_id'])):
        if all(abs(c['frame_id']-e['frame_id'])>=cfg.min_gap for e in events):events.append(c)
    events.sort(key=lambda e:e['frame_id'])
    return events,dict(method=mode,post_mode=post_mode,rejected_outside_table=outside,
                       independent_checks=checked,rejected_independent_support=unsupported,
                       independent_support_fallbacks=fallback,candidates=len(candidates),events=len(events),
                       removed_outlier_frames=removed,interpolated_frames=filled,candidate_filter=filter_diagnostic,
                       smoothing=smoothing,quadratic_ranking=ranking)
