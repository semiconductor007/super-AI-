"""Trace missed events and inspect historical pose coverage, without new inference."""
import ast
import json
import math
import hashlib
import argparse
from pathlib import Path
from types import SimpleNamespace
from collections import Counter
import numpy as np

ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
BASE=ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A'
OLD=ROOT/'experiments/20261002_sg_timefit/runs/full_control/outputs/diagnostics'
MIRROR=Path('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/annotation-interval-20261003')
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    if p.exists():raise FileExistsError(p)
    p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def near(rows,f):
    def frame(r):
        return r.get('frame_id',r.get('center',r.get('event',r.get('candidate',{})).get('frame_id',-100)))
    return [r for r in rows if abs(frame(r)-f)<=1]
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--revision',default='v002');args=parser.parse_args()
    cases=read(EXP/'analysis/cases.json');controls=read(EXP/'analysis/controls.json')
    source=MIRROR/'participant/pingpang/participant/table_contact_v2/wrists.py'
    config=ROOT/'participant/pingpang/participant/configs/table_contact_v2.json'
    tree=ast.parse(source.read_text(encoding='utf-8'));cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WristFilter')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='filter_with_poses')
    namespace={'np':np};exec(compile(ast.Module(body=[method],type_ignores=[]),str(source),'exec'),namespace)
    wrist=SimpleNamespace(config=read(config)['pose'])
    traces=[];pose=[]
    for c in cases+controls:
        e=c['event'];v=e['video_id'];f=e['frame_id'];d=read(BASE/'diagnostics'/f'{v}_events.json')
        old=read(OLD/f'{v}_events.json');poses={int(k):val for k,val in old['diagnostics']['candidate_filter']['poses'].items()}
        _,ev=namespace['filter_with_poses'](wrist,[e],poses,(1920,1080))
        pose.append(dict(id=c['id'],kind=c['kind'],event=e,available=f in poses,**ev['evidence'][0]))
        if c['kind']=='FN':
            raw={r['observed_frame_id']:r['detection'] for r in d['raw_detections'] if not r['center_is_padding']}
            sections={'baseline':d['baseline_events'],'e03_candidates':d['e03']['candidates'],'e03_suppressed':d['e03']['suppressed_gap'],
                      'combined':d['combined_before_filter'],'two_d':d['automatic_z']['current_2d'],'release':d['local_release']['decisions'],
                      'z_candidates':d['automatic_z']['candidates'],'z_events':d['automatic_z']['events'],'z_windows':d['automatic_z']['windows'],
                      'fusion':d['automatic_z']['fused'],'joint':d['z_joint_v001']['decisions'],
                      'plane':d['z_plane_v001']['decisions'],'short_gap':d['z_gap_v001']['short_gap_decisions'],'long_gap':d['z_gap_v001']['one_sided_decisions']}
            traces.append(dict(id=c['id'],event=e,reference_status=d['automatic_z']['status'],
                               raw_near=[dict(frame=g,detection=raw.get(g),distance_to_gt=None if not raw.get(g) else math.hypot(raw[g]['x']-e['x'],raw[g]['y']-e['y'])) for g in range(max(0,f-1),f+2)],
                               near_stages={k:near(rows,f) for k,rows in sections.items()}))
    summary={kind:dict(total=sum(r['kind']==kind for r in pose),available=sum(r['kind']==kind and r['available'] for r in pose),
                        reliable=sum(r['kind']==kind and r['nearest_wrist_distance_over_forearm'] is not None for r in pose),
                        old_veto_triggers=[r['id'] for r in pose if r['kind']==kind and r['rejected']]) for kind in ['FP','FN','TP']}
    save(EXP/f'analysis/miss_traces_{args.revision}.json',traces)
    save(EXP/f'analysis/historical_pose_{args.revision}.json',dict(scope='Coverage and old-rule diagnostic only. Incomplete, historically selected frames. Current ball coordinates; historical image poses. No full performance estimate.',source_sha256=sha(source),config_sha256=sha(config),config=wrist.config,summary=summary,events=pose))
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    print('Nearest available TP controls:',[(r['id'],r['nearest_wrist_distance_over_forearm']) for r in sorted([r for r in pose if r['kind']=='TP' and r['nearest_wrist_distance_over_forearm'] is not None],key=lambda r:r['nearest_wrist_distance_over_forearm'])[:8]])
    for t in traces:
        print(t['id'],t['reference_status'])
        for k in ['fusion','joint','plane','short_gap','long_gap']:
            if t['near_stages'][k]:print(k,str(t['near_stages'][k])[:2000])

if __name__=='__main__':main()
