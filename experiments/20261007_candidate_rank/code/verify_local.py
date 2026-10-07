"""Check meaningful ranking failure paths without importing GPU packages."""
import ast
import hashlib
import importlib.util
import json
import sys
import zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m
def run():
    rank=load('rank_checks',ROOT/'participant/pingpang/participant/contact_rank_v4/ranking.py')
    mirror=Path(r'C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\annotation-interval-20261003')
    lazy=load('lazy_checks',mirror/'participant/pingpang/participant/contact_lazy_v3/scheduling.py')
    checks=[]
    def check(name,test):test();checks.append(dict(name=name,passed=True))
    def scenario(candidates,ratios,rejected=()):
        def infer(c):return {x['frame_id']:{} for x in c}
        def classify(c,p):return c['frame_id'] not in rejected,dict(frame_id=c['frame_id'],nearest_wrist_distance_over_forearm=ratios[c['frame_id']],rejected=c['frame_id'] in rejected)
        return infer,classify
    c=[dict(frame_id=10,x=1.,y=2.,score=.95),dict(frame_id=14,x=3.,y=4.,score=.90),dict(frame_id=25,x=5.,y=6.,score=.80)]
    def unknown():
        infer,cl=scenario(c,{10:None,14:None,25:None});old,_=lazy.lazy_nms(c,infer,cl);new,_=rank.rank_candidates(c,infer,cl)
        assert [{k:e[k] for k in ['frame_id','x','y','score']} for e in new]==old
    check('unknown_pose_preserves_original_selection',unknown)
    def near_real():
        infer,cl=scenario(c,{10:.679,14:.889,25:3.});events,_=rank.rank_candidates(c,infer,cl)
        assert [e['frame_id'] for e in events]==[14,25]
        assert events[0]['x']==3. and events[0]['y']==4.
    check('real_contact_near_wrist_kept_by_relative_order_not_new_veto',near_real)
    def veto():
        infer,cl=scenario(c,{10:20.,14:1.,25:1.},rejected=[10]);events,_=rank.rank_candidates(c,infer,cl)
        assert [e['frame_id'] for e in events]==[14,25]
    check('vetoed_high_score_cannot_suppress_valid_candidate',veto)
    def invalid():
        infer,cl=scenario(c,{10:float('nan'),14:1.,25:1.})
        try:rank.rank_candidates(c,infer,cl)
        except ValueError:return
        raise AssertionError('Nonfinite evidence was silently used')
    check('nonfinite_pose_evidence_rejected',invalid)
    for p in list((EXP/'code').glob('*.py'))+list((ROOT/'participant/pingpang/participant/contact_rank_v4').glob('*.py')):
        ast.parse(p.read_text(encoding='utf-8'))
    checks.append(dict(name='new_source_syntax',passed=True))
    unchanged=[];missing_media=[]
    with zipfile.ZipFile(ROOT/'participant.zip') as archive:
        for info in archive.infolist():
            if info.is_dir():continue
            name=info.filename
            if not info.flag_bits&0x800:
                try:name=name.encode('cp437').decode('utf-8')
                except UnicodeError:pass
            path=ROOT/name
            if not path.is_file():
                assert name.endswith('.mp4') and '/public_data/videos/' in name,'Missing protected non-media file '+name
                missing_media.append(name);continue
            assert hashlib.sha256(path.read_bytes()).digest()==hashlib.sha256(archive.read(info)).digest(),name
            unchanged.append(name)
    checks.append(dict(name='available_official_original_files_unchanged',passed=True,files=len(unchanged),missing_media=len(missing_media),full_server_integrity_pending=True))
    (EXP/'analysis/local_checks.json').write_text(json.dumps(dict(checks=checks),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Passed',len(checks),'checks;',len(unchanged),'available official files unchanged;',len(missing_media),'media files absent locally')

if __name__=='__main__':run()
