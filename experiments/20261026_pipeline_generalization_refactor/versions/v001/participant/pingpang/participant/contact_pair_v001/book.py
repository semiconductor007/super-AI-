"""Exact frozen candidate bookkeeping; replay/training imports omitted."""
def identity(p):return p['frame_id'],p['x'],p['y']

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
