"""Bounded local region validity. Ambiguity never reactivates a coarse box."""
import cv2
import numpy as np
from .table_geometry import ordered,polygon_iou


def signature(frame_rgb):
    gray=cv2.cvtColor(cv2.resize(frame_rgb,(160,90)),cv2.COLOR_RGB2GRAY).astype(float)/255
    # Lower score strip is excluded. Spatial tiles still include some players;
    # invalidating on motion is a conservative fallback, not camera proof.
    return cv2.resize(gray[:72],(16,8),interpolation=cv2.INTER_AREA)


def changed(before,after,cfg):
    if before is None:return False
    delta=np.abs(before-after)
    return bool(delta.mean()>cfg['scene_change_mean'] and
                (delta>cfg['scene_change_tile_delta']).mean()>cfg['scene_change_tile_fraction'])


def region_at(frame_id,samples,cuts,meta,cfg):
    neutral=dict(state='unavailable',reason='disabled',region=None,sample_frame_ids=[],
                 valid_frame_range=None,coverage_evidence=[],uncertainty_px=None,reliability=0.)
    if not cfg['enabled']:return neutral
    if meta.n_frames/meta.fps>cfg['max_video_seconds']:return dict(neutral,reason='long_video_outside_scope')
    boundaries=sorted(set([0,meta.n_frames]+list(cuts)))
    left=max(x for x in boundaries if x<=frame_id);right=min(x for x in boundaries if x>frame_id)
    local=[p for p in samples if left<=p['frame_id']<right and
           abs(p['frame_id']-frame_id)<=cfg['max_sample_age_frames']]
    if len(local)<cfg['minimum_samples']:return dict(neutral,reason='insufficient_local_samples',valid_frame_range=[left,right-1])
    local=sorted(local,key=lambda p:(abs(p['frame_id']-frame_id),p['frame_id']))[:cfg['minimum_samples']]
    local.sort(key=lambda p:p['frame_id']);ids=[p['frame_id'] for p in local]
    if not (min(ids)<=frame_id<=max(ids)):
        return dict(neutral,reason='outside_observation_bracket',sample_frame_ids=ids)
    if any(p['state']!='usable' for p in local):
        return dict(neutral,state='uncertain',reason='local_geometry_uncertain',sample_frame_ids=ids,
                    coverage_evidence=[dict(frame_id=p['frame_id'],state=p['state'],reason=p['reason']) for p in local])
    quads=[ordered(p['region']) for p in local]
    ref=quads[0]
    quads=[min([np.roll(q,k,axis=0) for k in range(4)],key=lambda q:float(np.sum((q-ref)**2))) for q in quads]
    agreement=min(polygon_iou(a,b) for i,a in enumerate(quads) for b in quads[i+1:])
    if agreement<cfg['region_iou_threshold']:
        return dict(neutral,state='uncertain',reason='local_surface_disagreement',sample_frame_ids=ids)
    q=np.median(quads,axis=0)
    variation=float(max(np.linalg.norm(p-q,axis=1).max() for p in quads))
    uncertainty=max(p['uncertainty_px'] for p in local)+variation
    return dict(neutral,state='usable',reason='three_bracketing_consistent_surfaces',region=q.tolist(),
                sample_frame_ids=ids,valid_frame_range=[min(ids),max(ids)],
                coverage_evidence=[p['coverage_evidence'] for p in local],
                uncertainty_px=uncertainty,reliability=agreement)


def select(events,samples,cuts,meta,cfg):
    selected=[];decisions=[]
    for p in events:
        prior=region_at(p['frame_id'],samples,cuts,meta,cfg);distance=0.;penalty=0.
        if prior['state']=='usable':
            signed=cv2.pointPolygonTest(np.asarray(prior['region'],np.float32),(float(p['x']),float(p['y'])),True)
            padding=cfg['padding_at_1080']*meta.height/1080+prior['uncertainty_px']
            distance=max(0.,-signed-padding)
            scale=max(cfg['distance_scale_at_1080']*meta.height/1080,2*prior['uncertainty_px'])
            penalty=cfg['penalty_strength']*prior['reliability']*min(1.,distance/scale)
        score=1.-penalty;keep=score>=cfg['minimum_spatial_score']
        if keep:selected.append(dict(p))
        decisions.append(dict(event=dict(p),prior=prior,outside_distance_px=distance,spatial_score=score,
                              kept=keep,event_probability=False))
    return selected,dict(decisions=decisions,cuts=cuts,post_gate=True,coordinate_adjustment=False,
                         baseline_events=len(events),selected_events=len(selected))
