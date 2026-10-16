"""Frozen image-evidence feasibility probe. No GT, model inference or video IDs."""
import math
import cv2
import numpy as np

CONFIG = dict(gray_scale=2, heatmap_width=512, heatmap_height=288,
              context_radius_frames=8, minimum_context_separation_frames=3,
              context_per_side=2, observation_gap_frames=2,
              patch_radius_heat_cells=6, center_radius_heat_cells=2,
              minimum_motion_heat_cells=2, registration_error_heat_cells=.5,
              noise_floor_gray=2., structure_sigma=6., foreground_sigma=6.,
              background_match_sigma=2., context_consistency_sigma=3.,
              minimum_brightness_headroom_sigma=6.)

def xy(H, points):
    points=np.asarray(points,dtype=np.float64)
    q=np.concatenate([points,np.ones((*points.shape[:-1],1))],axis=-1)@np.asarray(H).T
    if not np.isfinite(q).all() or np.any(np.abs(q[...,2])<1e-9):return None
    return q[...,:2]/q[...,2,None]

def accepted(reg):
    if reg is None or reg.get('status')!='accepted':return False
    if reg.get('reason')=='reference_identity':return True
    r=reg.get('stats',{}).get('holdout_p75_px')
    return isinstance(r,(int,float)) and math.isfinite(r) and r>=0

def error(reg):
    return 0. if reg.get('reason')=='reference_identity' else reg['stats']['holdout_p75_px']

def patch(frame, points, scale):
    h,w=frame.shape;coords=points/scale
    if np.any(coords[...,0]<1) or np.any(coords[...,0]>w-2) or np.any(coords[...,1]<1) or np.any(coords[...,1]>h-2):return None
    return cv2.remap(frame,coords[...,0].astype(np.float32),coords[...,1].astype(np.float32),cv2.INTER_LINEAR).astype(np.float32)

def point_evidence(f,raw,regs,gray,width,height,cfg=CONFIG):
    reg=regs.get(f);ob=raw.get(f);cell=max(width/cfg['heatmap_width'],height/cfg['heatmap_height'])
    if f not in gray or ob is None or ob['conf']<.75 or not accepted(reg):return dict(state='unknown',reason='missing_observation_or_registration')
    max_error=cfg['registration_error_heat_cells']*cell
    if error(reg)>max_error:return dict(state='unknown',reason='registration_not_resolved_at_ball_scale',error_px=error(reg),limit_px=max_error)
    scale=cfg['gray_scale'];radius=math.ceil(cfg['patch_radius_heat_cells']*cell/scale)
    axis=np.arange(-radius,radius+1,dtype=np.float64)*scale;xx,yy=np.meshgrid(axis,axis)
    points=np.stack([xx+ob['x'],yy+ob['y']],axis=-1)
    current=patch(gray[f],points,scale)
    if current is None:return dict(state='unknown',reason='patch_out_of_image')
    ref_points=xy(reg['H_source_to_reference'],points)
    center_ref=xy(reg['H_source_to_reference'],[[ob['x'],ob['y']]])[0]
    context=[]
    for side in [-1,1]:
        picked=[]
        for step in range(cfg['minimum_context_separation_frames'],cfg['context_radius_frames']+1):
            g=f+side*step
            rg=regs.get(g)
            if g not in gray or not accepted(rg) or error(rg)>max_error:continue
            # A slow/returning ball near this physical position contaminates background.
            other=raw.get(g)
            if other and other['conf']>=.75:
                other_ref=xy(rg['H_source_to_reference'],[[other['x'],other['y']]])
                if other_ref is None:continue
                if np.linalg.norm(other_ref[0]-center_ref)<=cfg['center_radius_heat_cells']*cell:continue
            try:source=xy(np.linalg.inv(np.asarray(rg['H_source_to_reference'])),ref_points)
            except np.linalg.LinAlgError:continue
            if source is None:continue
            image=patch(gray[g],source,scale)
            if image is None:continue
            picked.append((g,image))
            if len(picked)==cfg['context_per_side']:break
        if len(picked)<cfg['context_per_side']:return dict(state='unknown',reason='insufficient_independent_context',side=side,available=len(picked))
        context.extend(picked)
    stack=np.stack([r[1] for r in context]);background=np.median(stack,axis=0)
    mask=xx*xx+yy*yy<=(cfg['center_radius_heat_cells']*cell)**2
    ring=(xx*xx+yy*yy>=(3*cell)**2)&(xx*xx+yy*yy<=(5*cell)**2)
    residual=current-background;offset=float(np.median(residual[ring]));residual-=offset
    robust_noise=1.4826*float(np.median(np.abs(residual[ring]-np.median(residual[ring]))))
    noise=max(cfg['noise_floor_gray'],robust_noise)
    center_change=float(np.max(np.abs(residual[mask])))/noise
    structure=float(np.max(background[mask])-np.median(background[ring]))/noise
    headroom=float(255-np.max(background[mask]))/noise
    consistency=float(np.max(np.std(stack,axis=0)[mask]))/noise
    data=dict(context_frames=[g for g,_ in context],noise_gray=noise,center_change_sigma=center_change,
              structure_sigma=structure,headroom_sigma=headroom,context_variation_sigma=consistency,brightness_offset=offset)
    if center_change>cfg['foreground_sigma']:return dict(state='foreground',reason='visible_temporal_change',**data)
    if structure<cfg['structure_sigma']:return dict(state='unknown',reason='no_positive_background_structure',**data)
    if headroom<cfg['minimum_brightness_headroom_sigma']:return dict(state='unknown',reason='bright_marking_can_hide_ball',**data)
    if consistency>cfg['context_consistency_sigma']:return dict(state='unknown',reason='unstable_or_occluded_context',**data)
    if center_change>cfg['background_match_sigma']:return dict(state='unknown',reason='ambiguous_temporal_difference',**data)
    return dict(state='background_like',reason='persistent_structure_without_resolved_foreground',**data)

def event_evidence(event,raw,regs,gray,width,height,direct_z=False,cfg=CONFIG):
    if direct_z:return dict(proposal_reject=False,state='protected',reason='direct_z_event_preserved')
    f=event['frame_id'];observed=sorted(g for g,r in raw.items() if r is not None and r['conf']>=.75)
    if f not in observed:return dict(proposal_reject=False,state='unknown',reason='event_observation_unavailable')
    i=observed.index(f)
    if i==0 or i+1==len(observed):return dict(proposal_reject=False,state='unknown',reason='two_sides_unavailable')
    frames=observed[i-1:i+2]
    if max(f-frames[0],frames[2]-f)>cfg['observation_gap_frames']:return dict(proposal_reject=False,state='unknown',reason='observation_gap')
    physical=[]
    for g in frames:
        if not accepted(regs.get(g)):return dict(proposal_reject=False,state='unknown',reason='registration_unknown')
        p=xy(regs[g]['H_source_to_reference'],[[raw[g]['x'],raw[g]['y']]])
        if p is None:return dict(proposal_reject=False,state='unknown',reason='invalid_projection')
        physical.append(p[0])
    diameter=max(float(np.linalg.norm(a-b)) for a in physical for b in physical)
    cell=max(width/cfg['heatmap_width'],height/cfg['heatmap_height'])
    if diameter<=cfg['minimum_motion_heat_cells']*cell:return dict(proposal_reject=False,state='unknown',reason='slow_or_stationary_trajectory',motion_px=diameter)
    records=[dict(frame_id=g,**point_evidence(g,raw,regs,gray,width,height,cfg)) for g in frames]
    # This is a proposal for feasibility tests, not a proven absence-of-ball detector.
    reject=all(r['state']=='background_like' for r in records)
    return dict(proposal_reject=reject,state='background_proposal' if reject else 'keep',reason='three_real_observation_patches',frames=frames,point_evidence=records,motion_px=diameter)
