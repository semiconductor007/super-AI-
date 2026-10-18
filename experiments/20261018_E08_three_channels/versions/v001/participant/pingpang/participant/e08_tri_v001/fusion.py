"""Same-real-frame arithmetic mean; unchanged .7 threshold and centroid decoder."""
import numpy as np


def same_frame_heat(windows, frame_id):
    observations=[];sources=[]
    for channel in range(3):
        end=frame_id+2-channel
        if end>=2 and end in windows:
            observations.append(windows[end][channel])
            sources.append({'input_end':end,'channel':channel,'observed_frame_id':frame_id})
    if not observations:
        # Short clips have no complete real triplet: keep the original ch1 result.
        end=frame_id+1
        return windows[end][1], [{'input_end':end,'channel':1,'observed_frame_id':frame_id,'legacy_short_clip_fallback':True}]
    if len(observations)==1:return observations[0],sources
    return np.mean(np.stack(observations),axis=0,dtype=np.float32),sources


def decode(heat,width,height):
    mask=heat>.7
    if not mask.any():return None
    ys,xs=np.nonzero(mask);weights=heat[ys,xs].astype(np.float64);total=weights.sum()
    return {'x':float((xs*weights).sum()/total)*width/512,
            'y':float((ys*weights).sum()/total)*height/288,'conf':float(heat[mask].max())}
