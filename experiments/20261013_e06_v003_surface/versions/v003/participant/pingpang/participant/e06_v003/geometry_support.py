"""Image-only whole-surface heuristics. Not a contact classifier.

Full image proposals allow a coarse half-table box to be challenged.
Uncertain regions are diagnostic only and cannot delete predictions.
"""
import cv2
import numpy as np


def ordered(points):
    q=np.asarray(points,dtype=np.float32).reshape(4,2)
    q=q[np.argsort(np.arctan2(q[:,1]-q[:,1].mean(),q[:,0]-q[:,0].mean()))]
    return np.roll(q,-int(np.argmin(q[:,0]+q[:,1])),axis=0)


def polygon_iou(a,b):
    a=np.asarray(a,np.float32);b=np.asarray(b,np.float32)
    aa=abs(cv2.contourArea(a));bb=abs(cv2.contourArea(b))
    inter,_=cv2.intersectConvexConvex(a,b)
    return float(inter/max(aa+bb-inter,1e-8))


def edge_points(a,b,n=80):
    return np.asarray(a)[None,:]+np.linspace(0,1,n)[:,None]*(np.asarray(b)-np.asarray(a))[None,:]


def lookup(image,points):
    h,w=image.shape[:2];p=np.rint(points).astype(int)
    return image[p[:,1].clip(0,h-1),p[:,0].clip(0,w-1)]


def line_intersection(p1,p2,q1,q2):
    p1,p2,q1,q2=[np.asarray(x,float) for x in (p1,p2,q1,q2)]
    m=np.column_stack((p2-p1,-(q2-q1)))
    if abs(np.linalg.det(m))<1e-6:return None
    t,u=np.linalg.solve(m,q1-p1)
    return p1+t*(p2-p1),float(t),float(u)


def cross_line_evidence(q,lines,gray,lab,cfg):
    best=None
    # A net must cross the interior, meet opposing side boundaries and
    # contain dark material. A white longitudinal center line is insufficient.
    for line in lines:
        a,b=np.asarray(line[:2],float),np.asarray(line[2:],float)
        for side in (0,1):
            left=line_intersection(a,b,q[side],q[(side+1)%4])
            right=line_intersection(a,b,q[(side+2)%4],q[(side+3)%4])
            if left is None or right is None:continue
            p,t,u=left;r,t2,u2=right
            lo=cfg['net_center_min_fraction']
            if not (lo<=u<=1-lo and lo<=u2<=1-lo):continue
            length=np.linalg.norm(r-p)
            coverage=np.linalg.norm(b-a)/max(length,1)
            if coverage<cfg['net_min_side_coverage'] or not (-.2<=min(t,t2) and max(t,t2)<=1.2):continue
            center=(p+r)/2;direction=(r-p)/max(length,1)
            normal=np.array([-direction[1],direction[0]])
            offset=max(5.,min(np.linalg.norm(q[(side+1)%4]-q[side]),
                                  np.linalg.norm(q[(side+3)%4]-q[(side+2)%4]))*.16)
            points=edge_points(p,r,70)[7:-7]
            if not all(cv2.pointPolygonTest(q.astype(np.float32),tuple(map(float,x)),False)>0
                       for x in (center+normal*offset,center-normal*offset)):continue
            near1=lookup(gray,points+normal*offset).astype(float)
            near2=lookup(gray,points-normal*offset).astype(float)
            dark=lookup(gray,points).astype(float)<(near1+near2)/2-cfg['net_dark_delta']
            dark_fraction=float(dark.mean())
            color1=np.median(lookup(lab,points+normal*offset).astype(float),axis=0)
            color2=np.median(lookup(lab,points-normal*offset).astype(float),axis=0)
            color_distance=float(np.linalg.norm(color1-color2))
            if dark_fraction<cfg['net_dark_fraction'] or color_distance>cfg['max_surface_color_distance']:continue
            evidence=dict(line=[p.tolist(),r.tolist()],detected_segment=line.tolist(),
                          side_parameters=[u,u2],dark_fraction=dark_fraction,
                          side_coverage=float(min(1.,coverage)),surface_color_distance=color_distance)
            if best is None or dark_fraction>best['dark_fraction']:best=evidence
    return best


def extract_region(frame_rgb,observations,frame_id,cfg):
    h0,w0=frame_rgb.shape[:2];width=cfg['thumbnail_width']
    h=round(h0*width/w0);im=cv2.resize(frame_rgb,(width,h),interpolation=cv2.INTER_AREA)
    sy=h/h0;sx=width/w0
    seeds=[]
    for ob in observations:
        box=ob.get('box',[]);score=ob.get('score',0)
        if len(box)!=4 or not np.isfinite(box).all() or not np.isfinite(score):continue
        if score<cfg['min_table_confidence'] or score>1:continue
        if not (0<=box[0]<box[2]<=w0 and 0<=box[1]<box[3]<=h0):continue
        seeds.append(np.asarray(box,float)*[sx,sy,sx,sy])
    neutral=dict(frame_id=frame_id,state='unavailable',reason='no_valid_coarse_table',region=None,
                 coverage_evidence=None,uncertainty_px=None,proposals=[],event_probability=False)
    if not seeds:return neutral
    hsv=cv2.cvtColor(im,cv2.COLOR_RGB2HSV);gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY)
    lab=cv2.cvtColor(im,cv2.COLOR_RGB2LAB);edges=cv2.Canny(gray,50,130)
    distance=cv2.distanceTransform(255-edges,cv2.DIST_L2,3)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,25,minLineLength=25,maxLineGap=15)
    lines=np.empty((0,4),float) if lines is None else lines.reshape(-1,4).astype(float)
    masks=[('edge',cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8)))]
    hue=[]
    for b in seeds:
        x0,y0,x1,y1=np.rint(b).astype(int);roi=hsv[y0:y1,x0:x1]
        values=roi[:,:,0][(roi[:,:,1]>=cfg['saturation_floor'])&(roi[:,:,2]>=35)]
        hist=np.bincount(values//6,minlength=30)
        hue.extend(int(k*6+3) for k in np.argsort(hist)[-3:] if hist[k]>0)
    for center in sorted(set(hue)):
        d=np.abs(hsv[:,:,0].astype(int)-center);d=np.minimum(d,180-d)
        mask=((d<=cfg['hue_radius'])&(hsv[:,:,1]>=cfg['saturation_floor'])&(hsv[:,:,2]>=35)).astype(np.uint8)*255
        mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
        masks.append((f'hue_{center}',mask))
    proposals=[]
    for origin,mask in masks:
        contours,_=cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            hull=cv2.convexHull(contour);area=cv2.contourArea(hull)
            if not (cfg['min_region_area_fraction']*width*h<=area<=cfg['max_region_area_fraction']*width*h):continue
            poly=cv2.approxPolyDP(hull,.025*cv2.arcLength(hull,True),True)
            if len(poly)!=4 or not cv2.isContourConvex(poly):continue
            q=ordered(poly)
            x,y,w,hh=cv2.boundingRect(q)
            if hh<cfg['min_height_at_360']*h/360:continue
            seed_support=0.
            for b in seeds:
                intersection=max(0,min(x+w,b[2])-max(x,b[0]))*max(0,min(y+hh,b[3])-max(y,b[1]))
                seed_support=max(seed_support,intersection/max((b[2]-b[0])*(b[3]-b[1]),1))
            if seed_support<cfg['min_seed_overlap_fraction']:continue
            support=[float((lookup(distance,edge_points(q[k],q[(k+1)%4]))<=cfg['edge_support_distance_at_640']).mean()) for k in range(4)]
            net=cross_line_evidence(q,lines,gray,lab,cfg)
            accepted=min(support)>=cfg['edge_support_fraction'] and net is not None
            reason='boundary_and_internal_dark_crossline' if accepted else 'missing_outer_edge_or_net_evidence'
            proposal=dict(region=(q/[sx,sy]).tolist(),origin=origin,outer_edge_support=support,
                          internal_crossline=net,accepted=accepted,reason=reason,
                          area_fraction=float(area/(width*h)),seed_support=float(seed_support))
            if net is not None:
                proposal['internal_crossline']['line']=(np.asarray(net['line'])/[sx,sy]).tolist()
                proposal['internal_crossline']['detected_segment']=(np.asarray(net['detected_segment']).reshape(2,2)/[sx,sy]).tolist()
            if not any(polygon_iou(proposal['region'],p['region'])>.95 for p in proposals):proposals.append(proposal)
    good=[p for p in proposals if p['accepted']]
    base=dict(neutral,state='uncertain',reason='no_complete_surface_evidence',proposals=proposals)
    if not good:return base
    good.sort(key=lambda p:(min(p['outer_edge_support']),p['area_fraction']),reverse=True)
    if any(polygon_iou(good[0]['region'],p['region'])<cfg['ambiguity_iou_threshold'] for p in good[1:]):
        return dict(base,reason='competing_surface_regions')
    best=good[0]
    return dict(base,state='usable',reason='image_geometry_supported',region=best['region'],
                coverage_evidence=best,uncertainty_px=cfg['edge_support_distance_at_640']/sx,
                coverage_proof='heuristic outer edges plus interior dark crossline, not a formal guarantee')
