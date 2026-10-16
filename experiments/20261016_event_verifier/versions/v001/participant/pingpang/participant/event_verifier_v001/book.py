"""Candidate provenance and exact replay of frozen parent selection."""
from types import SimpleNamespace
from ..solution import Solution as OfficialSolution
from ..e03_events import EventConfig,generate_events
from ..e03_e06_v001.supplement import supplement
from ..e06_v001.prior import Config,select
from ..e05_gap_v001.release import release
from ..z_joint_v001.fusion import baseline_fuse,supported_fuse
from ..z_plane_v001.evidence_filter import filter_events as plane_filter
from ..z_gap_v001.strategies import filter_events as short_filter
from ..z_gap_v001.one_sided import filter_events as long_filter

def identity(p):return p['frame_id'],p['x'],p['y']
def raw_observations(d,fps=25):
    rows=[]
    for r in d['raw_detections']:
        if r['center_is_padding']:continue
        det=r['detection'];f=r['observed_frame_id']
        q=dict(frame_id=f,timestamp_sec=f/fps,visible=bool(det and det['conf']>=.75))
        if q['visible']:q.update(x=det['x'],y=det['y'],confidence=det['conf'])
        rows.append(q)
    return rows

def replay(d,width=1920,height=1080):
    """Regenerate all selector layers from raw detector/table/z cached inputs."""
    rows=d['raw_detections'];cursor=iter(rows)
    class Detector:
        def reset(self):pass
        def detect(self,*args):return next(cursor)['detection']
    sol=OfficialSolution();sol.det=Detector();sol.reset(None);base=[]
    for row in rows:
        base.extend(p.to_dict() for p in sol.process_frame(None,dict(frame_id=row['input_frame_id'],width=width,height=height)))
    base.extend(p.to_dict() for p in sol.finish_video(None))
    if base!=d['baseline_events']:raise ValueError('B0 replay differs')
    observations=raw_observations(d)
    _,e03=generate_events(observations,EventConfig(**d['e03']['config']))
    if e03['candidates']!=d['e03']['candidates']:raise ValueError('E03 replay differs')
    combined,_=supplement(base,e03['candidates'])
    if combined!=d['combined_before_filter']:raise ValueError('Supplement replay differs')
    cfg=Config();cfg_fields=d.get('e06_config')
    if cfg_fields:cfg=Config(**cfg_fields)
    prior=d['e06']['prior'];two,_=select(combined,prior,cfg)
    if two!=d['combo_final_original']:raise ValueError('E06 replay differs')
    two,_=release(two,e03['candidates'],observations,lambda p:bool(select([p],prior,cfg)[0]))
    if two!=d['automatic_z']['current_2d']:raise ValueError('E05 replay differs')
    primary=[]
    for c in d['automatic_z']['candidates']:
        if c['height_pass'] and c['xy_pass'] and (not primary or c['frame_id']-primary[-1]['frame_id']>=10):
            primary.append({k:c[k] for k in ('frame_id','x','y')})
    if primary!=d['automatic_z']['events']:raise ValueError('z selector replay differs')
    fused,_=baseline_fuse(primary,two)
    if fused!=d['automatic_z']['fused']:raise ValueError('Fusion replay differs')
    joint,_,_=supported_fuse(primary,two,d['automatic_z']['candidates'],width,height)
    if joint!=d['z_joint_v001']['final_output']:raise ValueError('Joint replay differs')
    plane,_=plane_filter(joint,d,'plane3')
    if plane!=d['z_plane_v001']['final_output']:raise ValueError('Plane replay differs')
    dims=dict(width=width,height=height)
    short,_=short_filter(plane,d,dims,'short_gap_plane');final,_=long_filter(short,d,dims)
    if short!=d['z_gap_v001']['after_short_gap'] or final!=d['z_gap_v001']['final_output']:raise ValueError('Gap replay differs')
    return final

def candidate_book(d):
    book={}
    stages=[('b0',d['baseline_events']),('e03',d['e03']['candidates']),('z_valley',d['automatic_z']['candidates']),
            ('2d_selected',d['automatic_z']['current_2d']),('z_selected',d['automatic_z']['events']),
            ('fusion',d['automatic_z']['fused']),('joint',d['z_joint_v001']['final_output']),
            ('plane',d['z_plane_v001']['final_output']),('final',d['z_gap_v001']['final_output'])]
    for name,events in stages:
        for p in events:
            key=identity(p)
            if key not in book:book[key]=dict(frame_id=p['frame_id'],x=p['x'],y=p['y'],stages=[])
            book[key]['stages'].append(name)
    # Also retain local y maxima that the B0 greedy 10-frame guard never emitted.
    points=[r for r in d['raw_detections'] if r['detection'] and r['detection']['conf']>=.75]
    for a,b,c in zip(points,points[1:],points[2:]):
        y=b['detection']['y'];prev=a['detection']['y'];nxt=c['detection']['y']
        if y>prev and y>=nxt and y-prev>=2 and y-nxt>=1:
            p=dict(frame_id=max(0,b['observed_frame_id']),x=b['detection']['x'],y=y);key=identity(p)
            if key not in book:book[key]=dict(**p,stages=[])
            book[key]['stages'].append('b0_unsuppressed_y_maximum')
    return sorted(book.values(),key=lambda r:(r['frame_id'],r['x'],r['y']))
