"""Conservative mask geometry. Usable is an evidence state, not a guarantee."""
import cv2
import numpy as np
from .geometry_support import ordered,polygon_iou,edge_points,lookup,cross_line_evidence


def from_probability(rgb,probability,frame_id,cfg):
    if probability.shape!=(320,640) or not np.isfinite(probability).all():raise ValueError('Require finite model640x320 output')
    h0,w0=rgb.shape[:2];im=cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR)
    mask=(probability>cfg['mask_threshold']).astype(np.uint8)
    neutral=dict(frame_id=frame_id,state='unavailable',reason='empty_surface_mask',region=None,
                 uncertainty_px=None,coverage_evidence=None,event_probability=False)
    count,labels,stats,_=cv2.connectedComponentsWithStats(mask,connectivity=8)
    if count<=1:return neutral
    largest=int(stats[1:,cv2.CC_STAT_AREA].max())
    ids=[i for i in range(1,count) if stats[i,cv2.CC_STAT_AREA]>=largest*cfg['component_relative_area']]
    major=np.isin(labels,ids).astype(np.uint8);ys,xs=np.nonzero(major)
    hull=cv2.convexHull(np.column_stack((xs,ys)).astype(np.float32));area=cv2.contourArea(hull)
    base=dict(neutral,state='uncertain',reason='invalid_surface_area',mask_pixels=int(mask.sum()),
              major_component_pixels=int(major.sum()),component_count=len(ids),proposal=None)
    if not cfg['min_region_area_fraction']<=area/(640*320)<=cfg['max_region_area_fraction']:return base
    poly=cv2.approxPolyDP(hull,cfg['polygon_epsilon']*cv2.arcLength(hull,True),True)
    if len(poly)!=4 or not cv2.isContourConvex(poly):return dict(base,reason='not_supported_quadrilateral')
    q=ordered(poly);scale=np.array([w0/640,h0/320]);base['proposal']=(q*scale).tolist()
    if float(np.ptp(q[:,1]))<cfg['min_height_at_320']:return dict(base,reason='thin_surface_projection')
    # Missing interior pixels can be occlusion. They are NEVER directly used
    # as non-table labels. Too much unsupported fill makes the whole prior neutral.
    hull_mask=np.zeros_like(mask);cv2.fillConvexPoly(hull_mask,np.rint(q).astype(np.int32),1)
    missing=float(((hull_mask>0)&(major==0)).sum()/max(int(hull_mask.sum()),1))
    if missing>cfg['maximum_hull_missing_fraction']:return dict(base,reason='unsupported_hull_completion',missing_fraction=missing)
    distance=cv2.distanceTransform(1-major,cv2.DIST_L2,3)
    support=[float((lookup(distance,edge_points(q[k],q[(k+1)%4]))<=cfg['boundary_distance_px']).mean()) for k in range(4)]
    if min(support)<cfg['perimeter_support']:return dict(base,reason='missing_outer_mask_support',perimeter_support=support)
    gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB)
    edges=cv2.Canny(gray,50,130);lines=cv2.HoughLinesP(edges,1,np.pi/180,25,minLineLength=25,maxLineGap=15)
    rgb_distance=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    rgb_support=[];contrasts=[];center=q.mean(axis=0)
    for k in range(4):
        a=q[k];b=q[(k+1)%4];pts=edge_points(a,b)[12:-12]
        support_rgb=float((lookup(rgb_distance,pts)<=cfg['boundary_distance_px']).mean());rgb_support.append(support_rgb)
        direction=b-a;normal=np.array([-direction[1],direction[0]])/max(np.linalg.norm(direction),1)
        if (center-(a+b)/2)@normal<0:normal=-normal
        offset=max(2.,min(6.,.12*min(np.linalg.norm(q[(k-1)%4]-a),np.linalg.norm(q[(k+2)%4]-b))))
        inside=np.median(lookup(lab,pts+normal*offset).astype(float),axis=0)
        outside=np.median(lookup(lab,pts-normal*offset).astype(float),axis=0)
        contrasts.append(float(np.linalg.norm(inside-outside)))
    if min(rgb_support)<cfg['rgb_outer_edge_support'] or min(contrasts)<cfg['outside_color_contrast']:
        return dict(base,reason='unproven_exterior_boundary',rgb_edge_support=rgb_support,outside_color_contrast=contrasts)
    lines=np.empty((0,4),float) if lines is None else lines.reshape(-1,4).astype(float)
    net=cross_line_evidence(q,lines,gray,lab,cfg)
    if net is None:return dict(base,reason='missing_interior_net_evidence',perimeter_support=support,missing_fraction=missing)
    evidence=dict(perimeter_support=support,rgb_edge_support=rgb_support,outside_color_contrast=contrasts,missing_fraction=missing,net=net,
                  components=len(ids),whole_table='heuristic supported perimeter and interior crossline; no formal proof')
    return dict(base,state='usable',reason='mask_perimeter_and_internal_crossline',region=base['proposal'],
                uncertainty_px=float(cfg['boundary_distance_px']*max(scale)),coverage_evidence=evidence)


def signature(rgb):
    thumb=cv2.resize(rgb,(160,90),interpolation=cv2.INTER_AREA)
    color=cv2.resize(thumb[:72],(16,8),interpolation=cv2.INTER_AREA).astype(float)/255
    gray=cv2.cvtColor(thumb[:72],cv2.COLOR_RGB2GRAY)
    edges=cv2.Canny(gray,50,130).astype(float)/255
    return dict(color=color,edges=edges)


def changed(before,after,cfg):
    if before is None:return False
    diff=np.abs(before['color']-after['color']).mean(axis=2)
    color=diff.mean()>cfg['scene_mean_delta'] and (diff>cfg['scene_tile_delta']).mean()>cfg['scene_tile_fraction']
    a=before['edges'].ravel();b=after['edges'].ravel()
    norm=float(np.linalg.norm(a)*np.linalg.norm(b));cosine=float(a@b/norm) if norm else 1.
    # A second structural signal still needs an image change. Player motion
    # can trigger conservative neutral fallback; no perfect-cut claim.
    structure=cosine<cfg['scene_edge_cosine'] and diff.mean()>cfg['scene_mean_delta']/2
    return bool(color or structure)
