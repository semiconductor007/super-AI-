"""Possible tabletop envelopes, with explicit unsupported boundary states.

RGB continuation is a proposal, not an oracle for whole-table completeness.
Multiple consistent half masks cannot approve deletion by consistency alone.
"""
import cv2
import numpy as np

def _hull(mask):
    ys,xs=np.nonzero(mask)
    if len(xs)<3:return None
    h=cv2.convexHull(np.column_stack((xs,ys)).astype(np.float32)).reshape(-1,2)
    return h if len(h)>=3 and cv2.contourArea(h)>0 else None

def _major(mask,relative):
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    if count<2:return np.zeros_like(mask,np.uint8)
    largest=stats[1:,cv2.CC_STAT_AREA].max()
    ids=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=relative*largest]
    return np.isin(labels,ids).astype(np.uint8)

def _lookup(a,pts):
    pts=np.rint(pts).astype(int)
    return a[pts[:,1].clip(0,a.shape[0]-1),pts[:,0].clip(0,a.shape[1]-1)]

def _boundary(im,region,cfg):
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB).astype(float)
    edges=cv2.Canny(gray,50,130);distance=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    center=region.mean(axis=0);evidence=[]
    for a,b in zip(region,np.roll(region,-1,axis=0)):
        direction=b-a;length=float(np.linalg.norm(direction))
        if length<cfg['minimum_edge_length']:continue
        pts=a[None]+np.linspace(.15,.85,50)[:,None]*direction
        normal=np.array([-direction[1],direction[0]])/length
        if (center-(a+b)/2)@normal<0:normal=-normal
        # Samples across a six-model-pixel strip avoid treating a dark
        # internal net/white center stripe alone as an exterior boundary.
        inside=np.median(_lookup(lab,pts+normal*6),axis=0)
        outside=np.median(_lookup(lab,pts-normal*6),axis=0)
        contrast=float(np.linalg.norm(inside-outside))
        support=float((_lookup(distance,pts)<=cfg['boundary_distance_px']).mean())
        evidence.append(dict(a=a.tolist(),b=b.tolist(),length=length,rgb_support=support,color_contrast=contrast,
                             supported=support>=cfg['rgb_outer_edge_support'] and contrast>=cfg['outside_color_contrast']))
    return evidence

def from_probability(rgb,probability,frame_id,cfg):
    if probability.shape!=(320,640) or not np.isfinite(probability).all():raise ValueError('Require finite320x640 probability')
    im=cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR)
    scale=np.array([rgb.shape[1]/640,rgb.shape[0]/320])
    neutral=dict(frame_id=frame_id,state='unavailable',reason='empty_mask',possible_regions=[],region=None,
                 uncertainty_px=cfg['boundary_uncertainty_at_1080']*rgb.shape[0]/1080,coverage_evidence=None,
                 whole_table_proven=False,event_probability=False)
    positive=_major(probability>cfg['mask_threshold'],cfg['component_relative_area']);mask_hull=_hull(positive)
    if mask_hull is None:return neutral
    lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB).astype(float)
    core=cv2.erode(positive,np.ones((3,3),np.uint8))>0
    if core.sum()<20:core=positive>0
    color=np.median(lab[core],axis=0)
    continuation=(np.linalg.norm(lab-color,axis=2)<=cfg['max_surface_color_distance']).astype(np.uint8)
    k=cfg['completion_close_kernel'];continuation=cv2.morphologyEx(continuation,cv2.MORPH_CLOSE,np.ones((k,k),np.uint8))
    # Keep every connected color completion that overlaps positive evidence.
    count,labels,stats,_=cv2.connectedComponentsWithStats(continuation,8)
    seeded=[i for i in range(1,count) if np.any((labels==i)&(positive>0))]
    completed=np.maximum(positive,np.isin(labels,seeded).astype(np.uint8))
    completed_hull=_hull(completed)
    hull=cv2.convexHull(np.concatenate([mask_hull,completed_hull])).reshape(-1,2)
    area=cv2.contourArea(hull)/(640*320)
    proposals=[(mask_hull*scale).tolist(),(completed_hull*scale).tolist()]
    base=dict(neutral,state='uncertain',reason='implausible_envelope_area',possible_regions=proposals,region=(hull*scale).tolist(),
              mask_pixels=int(positive.sum()),completion_pixels=int(completed.sum()),area_fraction=area)
    if not cfg['min_region_area_fraction']<=area<=cfg['max_region_area_fraction']:return base
    evidence=_boundary(im,hull,cfg)
    base['coverage_evidence']=dict(boundaries=evidence,color_median=color.tolist(),
        meaning='heuristic RGB exterior support; color continuation may still miss persistent occlusion or wrong-color unseen half')
    if len(evidence)<3 or not all(e['supported'] for e in evidence):return dict(base,reason='unsupported_possible_envelope_boundary')
    return dict(base,state='supported',reason='RGB_supported_possible_envelope')

def pool(samples,cfg):
    neutral=dict(state='uncertain',region=None,reliability=0.,reason='insufficient_samples',whole_table_proven=False)
    if len(samples)<cfg['minimum_samples']:return neutral
    if any(s['region'] is None for s in samples):return dict(neutral,reason='missing_positive_region')
    polys=[np.asarray(s['region'],np.float32) for s in samples]
    agreement=1.
    for i,a in enumerate(polys):
        for b in polys[i+1:]:
            inter,_=cv2.intersectConvexConvex(a,b)
            agreement=min(agreement,float(inter/max(cv2.contourArea(a)+cv2.contourArea(b)-inter,1e-8)))
    if agreement<cfg['region_iou_threshold']:return dict(neutral,reason='region_alignment_conflict',reliability=agreement)
    hull=cv2.convexHull(np.concatenate(polys)).reshape(-1,2)
    base=dict(neutral,region=hull.tolist(),reliability=agreement,uncertainty_px=max(s['uncertainty_px'] for s in samples),
              sample_frame_ids=[s['frame_id'] for s in samples])
    if not any(s['state']=='supported' for s in samples):return dict(base,reason='no_RGB_supported_outer_envelope')
    # Uncertain proposals are included in the union; their missing pixels or
    # unsupported crop boundaries never become direct negative evidence.
    return dict(base,state='supported',reason='aligned_possible_regions_with_RGB_boundary_evidence')
