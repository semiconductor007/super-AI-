"""Two frozen, label-free tests on final plane3 outputs."""
import math


def key(p):return p['frame_id'],p['x'],p['y']


def warp(H,p):
    q=[sum(a*b for a,b in zip(row,(p['x'],p['y'],1.))) for row in H]
    if not all(math.isfinite(v) for v in q) or abs(q[2])<1e-9:return None
    return q[0]/q[2],q[1]/q[2]


def distance_outside(p,quad):
    signs=[];dist=[]
    for a,b in zip(quad,quad[1:]+quad[:1]):
        dx,dy=b[0]-a[0],b[1]-a[1];n=dx*dx+dy*dy
        if n<1e-12:return None
        signs.append(dx*(p[1]-a[1])-dy*(p[0]-a[0]))
        t=max(0.,min(1.,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/n))
        dist.append(math.hypot(p[0]-a[0]-t*dx,p[1]-a[1]-t*dy))
    if all(x>=-1e-8 for x in signs) or all(x<=1e-8 for x in signs):return 0.
    return min(dist)


def make_context(d,meta):
    a=d['automatic_z'];fps=a.get('actual_container_fps')
    if not isinstance(fps,(float,int)) or not math.isfinite(fps) or fps<=0:fps=None
    return dict(raw={r['observed_frame_id']:r['detection'] for r in d['raw_detections'] if not r['center_is_padding']},
                regs={r['frame_id']:r for r in a['registration']},
                ref=next((r for r in a['reference_review'] if r['frame_id']==a.get('reference_frame') and r['geometry']['usable']),None),
                protected={key(p) for p in a['events']},fps=fps,width=meta['width'],height=meta['height'])


def short_gap_plane(p,c):
    f=p['frame_id'];fps=c['fps'];ref=c['ref']
    if fps is None or ref is None:return dict(reject=False,reason='unknown_clock_or_geometry')
    observed=sorted(g for g,r in c['raw'].items() if r is not None and r['conf']>=.75)
    if f not in observed:return dict(reject=False,reason='unknown_event_observation')
    j=observed.index(f)
    if j<1 or j+1>=len(observed):return dict(reject=False,reason='missing_both_sides')
    frames=observed[j-1:j+2]
    if max((f-frames[0])/fps,(frames[2]-f)/fps)>.08+1e-9:
        return dict(reject=False,reason='side_gap_above_existing_0.08s_limit',frames=frames)
    quad=[ref['keypoints_xy'][i] for i in (0,1,5,4)]
    evidence=[]
    for g in frames:
        reg=c['regs'].get(g)
        if reg is None or reg['status']!='accepted':return dict(reject=False,reason='unknown_registration',frames=frames)
        residual=reg.get('stats',{}).get('holdout_p75_px')
        if residual is None and reg.get('reason')=='reference_identity':residual=0.
        if residual is None or not math.isfinite(residual) or residual<0:
            return dict(reject=False,reason='unknown_registration_error',frames=frames)
        q=warp(reg['H_source_to_reference'],c['raw'][g])
        distance=distance_outside(q,quad) if q is not None else None
        margin=3*ref['geometry']['limit_px']+2*residual
        evidence.append(dict(frame_id=g,distance_px=distance,margin_px=margin,
                             outside=distance is not None and distance>margin))
    return dict(reject=all(e['outside'] for e in evidence),reason='three_nearby_real_observations',frames=frames,evidence=evidence)


def static_heatmap(p,c):
    fps=c['fps'];f=p['frame_id']
    if fps is None:return dict(reject=False,reason='unknown_clock')
    radius=max(2,math.ceil(.08*fps-1e-9))
    frames=list(range(f-radius,f+radius+1));obs=[]
    for g in frames:
        r=c['raw'].get(g)
        if r is None or r['conf']<.75:return dict(reject=False,reason='missing_contiguous_static_support',frames=frames)
        obs.append((r['x']*512/c['width'],r['y']*288/c['height']))
    diameter=max(math.dist(a,b) for a in obs for b in obs)
    return dict(reject=diameter<=2.,reason='full_window_heatmap_diameter',frames=frames,
                diameter_heatmap_px=diameter,threshold_heatmap_px=2.,span_sec=2*radius/fps)


def filter_events(events,d,meta,policy):
    if policy not in ('baseline','short_gap_plane','static_heatmap','combined'):raise ValueError(policy)
    context=make_context(d,meta);out=[];decisions=[]
    for p in events:
        if key(p) in context['protected']:
            a=b=dict(reject=False,reason='direct_z_event_protected')
        else:
            a=short_gap_plane(p,context);b=static_heatmap(p,context)
        reject=((policy in ('short_gap_plane','combined') and a['reject']) or
                (policy in ('static_heatmap','combined') and b['reject']))
        if not reject:out.append(dict(p))
        decisions.append(dict(event=dict(p),kept=not reject,geometry=a,static=b))
    return out,decisions
