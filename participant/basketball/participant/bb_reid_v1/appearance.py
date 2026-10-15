"""BoT-style proximity-gated appearance costs; original A association is fallback."""
import numpy as np
from ..bb_bytetrack_v1 import matching

def unit(x):
    x=np.asarray(x,np.float32); return x/max(float(np.linalg.norm(x)),1e-12)

def attach_features(tracks,features):
    if features is None: return
    for track in tracks:
        f=unit(features[track.detection_index])
        if np.linalg.norm(f)>.5: track.curr_feat=f; track.smooth_feat=f.copy()

def update_feature(track,observation):
    new=getattr(observation,'curr_feat',None)
    if new is None: return
    track.curr_feat=new.copy(); previous=getattr(track,'smooth_feat',None)
    track.smooth_feat=unit(new if previous is None else .9*previous+.1*new)

def association_cost(tracks,observations,original):
    if not tracks or not observations: return original
    proximity=matching.iou_distance(tracks,observations)>.5
    cost=np.ones_like(original)
    for i,track in enumerate(tracks):
        a=getattr(track,'smooth_feat',None)
        if a is None: continue
        for j,observation in enumerate(observations):
            b=getattr(observation,'curr_feat',None)
            if b is None or proximity[i,j]: continue
            distance=max(0,1-float(a@b))/2
            if distance<=.25: cost[i,j]=distance
    return np.minimum(original,cost)
