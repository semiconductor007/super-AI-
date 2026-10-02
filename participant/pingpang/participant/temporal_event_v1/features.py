"""Dense original-frame windows, with a fixed physical-time context and gap masks."""
from dataclasses import dataclass

import numpy as np

FEATURE_NAMES = (
    'x', 'y', 'observed', 'coordinate_known', 'confidence', 'sample_time_offset',
    'gap_duration', 'vx_per_40ms', 'vy_per_40ms', 'velocity_known',
    'table_relative_x', 'table_relative_y', 'table_width', 'table_height',
    'table_known', 'in_video',
)


@dataclass(frozen=True)
class FeatureConfig:
    sample_period: float = 0.04
    half_window: int = 6
    max_interpolation_gap: float = 0.24


def make_windows(track, timestamps, width, height, table_bounds=None, config=FeatureConfig()):
    """Return [original_frame, 13 samples, 16 channels] and coordinate evidence.

    A masked frame still gets an output window. Interpolation is evidence for a
    possible location, not a claim that a bounce happened. No GT is accepted here.
    Bounds use original pixel x1,y1,x2,y2; all times are decoded original PTS.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    n = len(t)
    if n < 2 or len(track) != n or min(width, height) <= 0:
        raise ValueError('Track/timestamp/dimension contract failed')
    if not np.isfinite(t).all() or not (np.diff(t) > 0).all():
        raise ValueError('Original frame timestamps must strictly increase')
    if [row['frame_id'] for row in track] != list(range(n)):
        raise ValueError('One row per original frame, with no compressed gaps, required')
    if config.half_window != 6 or config.sample_period != .04:
        raise ValueError('A1 preregistered context is 13 samples spaced 40ms apart')
    xy = np.full((n,2), np.nan, dtype=np.float64)
    conf = np.zeros(n, dtype=np.float64)
    for i,row in enumerate(track):
        if row.get('visible'):
            p=np.asarray([row.get('x'),row.get('y')],dtype=np.float64)
            c=float(row.get('confidence',0))
            if not np.isfinite(p).all() or not (0 <= p[0] < width and 0 <= p[1] < height):
                raise ValueError('Visible ball coordinate invalid')
            if not np.isfinite(c) or not 0 <= c <= 1:
                raise ValueError('Confidence must be a finite value in [0,1]')
            xy[i]=p/[width,height];conf[i]=c
    known = np.isfinite(xy).all(axis=1)
    visible_ids=np.flatnonzero(known)
    queries=t[:,None]+np.arange(-6,7)[None,:]*.04
    flat=queries.ravel()
    f=np.zeros((len(flat),len(FEATURE_NAMES)),dtype=np.float32)
    in_video=(flat >= t[0]-1e-8)&(flat <= t[-1]+1e-8)
    f[:,15]=in_video
    # Select a real frame near each time sample, without treating padding as data.
    right=np.searchsorted(t,flat).clip(0,n-1);left=(right-1).clip(0,n-1)
    nearest=np.where(abs(t[left]-flat)<=abs(t[right]-flat),left,right)
    tolerance=np.median(np.diff(t))*.51
    mapped=in_video&(abs(t[nearest]-flat)<=tolerance+1e-6)
    observed=mapped&known[nearest]
    f[observed,:2]=xy[nearest[observed]]
    f[:,2]=observed;f[:,3]=observed
    f[observed,4]=conf[nearest[observed]]
    f[mapped,5]=np.clip((t[nearest[mapped]]-flat[mapped])/.04,-3,3)
    if len(visible_ids)>=2:
        vt=t[visible_ids]
        r=np.searchsorted(vt,flat,side='right');l=r-1
        bracket=(l>=0)&(r<len(vt))&in_video
        l=l.clip(0,len(vt)-1);r=r.clip(0,len(vt)-1)
        span=vt[r]-vt[l]
        usable=bracket&(span>0)&(span<=config.max_interpolation_gap+1e-8)
        ii=np.flatnonzero(usable)
        alpha=(flat[ii]-vt[l[ii]])/span[ii]
        interp=xy[visible_ids[l[ii]]]*(1-alpha[:,None])+xy[visible_ids[r[ii]]]*alpha[:,None]
        missing=~observed[ii]
        f[ii[missing],:2]=interp[missing]
        f[ii,3]=1
        f[ii,6]=np.clip(span[ii]/config.max_interpolation_gap,0,1)
        velocity=(xy[visible_ids[r[ii]]]-xy[visible_ids[l[ii]]])*.04/span[ii,None]
        f[ii,7:9]=np.clip(velocity,-1,1);f[ii,9]=1
    if table_bounds is not None:
        b=np.asarray(table_bounds,dtype=float)
        if b.shape!=(4,) or not np.isfinite(b).all() or b[2]<=b[0] or b[3]<=b[1]:
            raise ValueError('Invalid table bounds')
        b=b/[width,height,width,height]
        use=in_video&(f[:,3]>0)
        f[use,10:12]=(f[use,:2]-(b[:2]+b[2:])/2)/(b[2:]-b[:2])
        f[in_video,12:14]=b[2:]-b[:2];f[in_video,14]=1
    f[:,10:12]=np.clip(f[:,10:12],-4,4)
    windows=f.reshape(n,13,len(FEATURE_NAMES))
    coordinates=windows[:,6,:2]*np.array([width,height],dtype=np.float32)
    coordinate_known=windows[:,6,3].astype(bool)
    coordinates[~coordinate_known]=np.nan
    assert np.isfinite(windows).all()
    return windows, coordinates, coordinate_known
