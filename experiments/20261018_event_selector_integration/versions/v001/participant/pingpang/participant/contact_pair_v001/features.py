"""Label-free features from the same complete parent diagnostic stream."""
import numpy as np
from collections import defaultdict
from .book import candidate_book

NAMES=['x','y','confidence','observed','vx','vy','velocity_known','delta_vx','delta_vy','turn_known',
       'previous_gap_sec','next_gap_sec','box_relative_x','box_relative_y','box_known','box_reliability',
       'z_x','z_y','z_bottom_m','z_known','z_interior_range_m','z_interior_count','z_interior_valley_fraction',
       'z_interior_known','e03_score','e03_score_known','b0_candidate','e03_candidate','z_candidate','parent_selected']

def make_features(d,n_frames,width=1920,height=1080,fps=25):
    x=np.zeros((n_frames,len(NAMES)),np.float32);index={s:i for i,s in enumerate(NAMES)}
    def setv(f,name,value):x[f,index[name]]=value
    raw={r['observed_frame_id']:r['detection'] for r in d['raw_detections'] if not r['center_is_padding']}
    observed=sorted(f for f,p in raw.items() if p and p['conf']>=.75 and 0<=f<n_frames)
    prior=d['e06']['prior'];box=prior.get('bounds') if prior.get('usable') else None
    windows={r['center']:r for r in d['automatic_z']['windows']};interior=defaultdict(list)
    for w in windows.values():
        if w['status']!='inferred':continue
        zs=w['z_bottom_m']
        for k in range(2,len(zs)-2):
            valley=zs[k]-zs[k-2]<0<zs[k+2]-zs[k] and zs[k]<=zs[k-1] and zs[k]<zs[k+1]
            interior[w['frames'][k]].append((zs[k],float(valley)))
    for j,f in enumerate(observed):
        p=raw[f];setv(f,'x',p['x']/width);setv(f,'y',p['y']/height);setv(f,'confidence',p['conf']);setv(f,'observed',1)
        a=observed[j-1] if j else None;b=observed[j+1] if j+1<len(observed) else None
        setv(f,'previous_gap_sec',min(1.,(f-a)/fps) if a is not None else 1.)
        setv(f,'next_gap_sec',min(1.,(b-f)/fps) if b is not None else 1.)
        def vel(g,h):return np.array([(raw[h]['x']-raw[g]['x'])/width,(raw[h]['y']-raw[g]['y'])/height])*fps/(h-g)
        if a is not None and f-a<=2:
            v=vel(a,f);setv(f,'vx',v[0]);setv(f,'vy',v[1]);setv(f,'velocity_known',1)
            if b is not None and b-f<=2:
                dv=vel(f,b)-v;setv(f,'delta_vx',dv[0]);setv(f,'delta_vy',dv[1]);setv(f,'turn_known',1)
        if box:
            setv(f,'box_relative_x',(p['x']-box[0])/(box[2]-box[0]));setv(f,'box_relative_y',(p['y']-box[1])/(box[3]-box[1]))
            setv(f,'box_known',1);setv(f,'box_reliability',prior['reliability'])
        w=windows.get(f)
        if w and w['status']=='inferred':
            k=w['frames'].index(f);xyz=w['old_world_m'][k]
            for name,value in [('z_x',xyz[0]/1.525),('z_y',xyz[1]/2.74),('z_bottom_m',w['z_bottom_m'][k]),('z_known',1)]:setv(f,name,value)
        if len(interior[f])>=2:
            z=[p[0] for p in interior[f]];setv(f,'z_interior_range_m',max(z)-min(z));setv(f,'z_interior_count',len(z)/10)
            setv(f,'z_interior_valley_fraction',sum(p[1] for p in interior[f])/len(z));setv(f,'z_interior_known',1)
    for c in d['e03']['centers']:
        if c.get('score') is not None and 0<=c['frame_id']<n_frames:
            setv(c['frame_id'],'e03_score',c['score']/100);setv(c['frame_id'],'e03_score_known',1)
    for c in candidate_book(d):
        f=c['frame_id']
        if not 0<=f<n_frames:raise ValueError('Candidate outside feature timeline')
        for stage,name in [('b0_unsuppressed_y_maximum','b0_candidate'),('b0','b0_candidate'),('e03','e03_candidate'),('z_valley','z_candidate'),('final','parent_selected')]:
            if stage in c['stages']:setv(f,name,1)
    if not np.isfinite(x).all():raise ValueError('Non-finite feature')
    return np.clip(x,-10,10)
