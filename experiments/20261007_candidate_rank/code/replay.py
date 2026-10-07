"""One fixed ranking change on verified historical caches; no GPU inference."""
import argparse
import ast
import hashlib
import importlib.util
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
MIRROR = Path(r'C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\annotation-interval-20261003')
BASE = ROOT / 'experiments/20261002_sg_timefit/runs/full_control/outputs'
DATA = ROOT / 'participant/pingpang/public_data'

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def dump(p, obj): p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
def lines(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def load_module(name, path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

def sources():
    candidate = ROOT/'participant/pingpang/participant/contact_rank_v4'
    return dict(ranking=candidate/'ranking.py', solution=candidate/'solution.py',
                config=ROOT/'participant/pingpang/participant/configs/contact_rank_v4.json',
                events=MIRROR/'participant/pingpang/participant/table_contact_v2/events.py',
                bounce=MIRROR/'participant/pingpang/participant/bounce_events.py',
                wrists=MIRROR/'participant/pingpang/participant/table_contact_v2/wrists.py',
                scorer=MIRROR/'experiments/blurball_20260929/code/scoring/score.py',
                lazy=MIRROR/'participant/pingpang/participant/contact_lazy_v3/scheduling.py',
                frozen_config=ROOT/'participant/pingpang/participant/configs/table_contact_v2.json',
                replay=Path(__file__))

def freeze():
    target=EXP/'protocol.json'
    if target.exists():raise FileExistsError('Protocol already frozen')
    provenance=read(ROOT/'experiments/20261002_architecture_review/analysis/provenance.json')['source_hashes']
    assets=[DATA/'manifest.json',DATA/'gt_public.jsonl',BASE/'predictions.jsonl']
    assets += [p for v in read(DATA/'manifest.json')['videos'] for p in [BASE/'diagnostics'/f"{v['video_id']}_track.jsonl",BASE/'diagnostics'/f"{v['video_id']}_events.json"]]
    for p in assets:
        rel=p.relative_to(ROOT).as_posix()
        if rel in provenance:assert sha(p)==provenance[rel],rel
    for name in ['events','bounce','wrists']:
        p=sources()[name];rel=p.relative_to(MIRROR).as_posix();assert sha(p)==provenance[rel],rel
    dump(target,dict(created_at=now(),baseline_commit='fd3f805b7ebdd7e014fd5c375bedfda588a94926',
                     scope='One public-development diagnostic. All 15 public clips already used in historical development. No independent validation claim.',
                     hypothesis='Continuous existing wrist clearance improves candidate order; original candidate gates, veto threshold and temporal NMS stay fixed.',
                     ranking='original_score * d/(1+d); unknown pose factor=1; tie original score then earlier frame',
                     search=False,training=False,new_weights=False,nms_gap=6,batch_size=4,
                     audit_cases=['FN02','FN06','FN07','FN09','FN11','FN15','FN17','FN19'],
                     source_hashes={k:sha(p) for k,p in sources().items()},
                     input_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in assets},
                     production_ready=False))

def replay():
    p=read(EXP/'protocol.json');out=EXP/'runs/cached_v1';out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter();dump(out/'run_status.json',dict(status='running',started_at=now(),gpu_inference=False))
    try:
        for name,path in sources().items():assert sha(path)==p['source_hashes'][name],name
        for rel,value in p['input_hashes'].items():assert sha(ROOT/rel)==value,rel
        sys.path.insert(0,str(MIRROR/'participant/pingpang'))
        from participant.table_contact_v2.events import detect_events
        from participant.contact_lazy_v3.scheduling import lazy_nms
        ranking=load_module('candidate_rank_replay',sources()['ranking'])
        scorer=load_module('candidate_rank_scorer',sources()['scorer'])
        # Compile the unchanged pure method, rather than faking/importing Torch.
        tree=ast.parse(sources()['wrists'].read_text(encoding='utf-8'))
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WristFilter')
        method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='filter_with_poses')
        namespace={'np':np};exec(compile(ast.Module(body=[method],type_ignores=[]),str(sources()['wrists']),'exec'),namespace)
        wrist=SimpleNamespace(config=read(sources()['frozen_config'])['pose'])
        videos=read(DATA/'manifest.json')['videos'];byid={v['video_id']:v for v in videos}
        truth=scorer.load_events(DATA/'gt_public.jsonl',byid,ground_truth=True)
        comparison=[];all_new=[];all_old=[];diagnostics={};checks=[]
        for v in videos:
            vid=v['video_id'];saved=read(BASE/'diagnostics'/f'{vid}_events.json');d=saved['diagnostics']
            track=lines(BASE/'diagnostics'/f'{vid}_track.jsonl')
            assert [x['frame_id'] for x in track]==list(range(v['n_frames']))
            trajectory=np.asarray([[x['frame_id'],x['x'] if x['visible'] else np.nan,x['y'] if x['visible'] else np.nan,x['confidence']] for x in track])
            candidates=[]
            def capture(items):candidates.extend(items);return items,{}
            detect_events(trajectory,d['table_bounds'],'independent_wrists',capture)
            poses={int(k):value for k,value in d['candidate_filter']['poses'].items()}
            assert all(c['frame_id'] in poses for c in candidates),'Incomplete full-control pose cache'
            def infer(items):return {c['frame_id']:poses[c['frame_id']] for c in items}
            def classify(c,rows):
                kept,result=namespace['filter_with_poses'](wrist,[c],rows,(v['width'],v['height']))
                return bool(kept),result['evidence'][0]
            baseline,_=lazy_nms(candidates,infer,classify,4,6)
            assert baseline==saved['events'],'Original candidate replay differs '+vid
            new,diag=ranking.rank_candidates(candidates,infer,classify,4,6)
            for event in new:
                assert {k:event[k] for k in ['frame_id','x','y','score']} in candidates
            assert all(new[i+1]['frame_id']-new[i]['frame_id']>=6 for i in range(len(new)-1))
            checks.append(dict(video_id=vid,baseline_exact=True,candidate_coordinates_preserved=True,pose_frames=len(poses),candidates=len(candidates)))
            oldscore=scorer.score_events(baseline,truth[vid]);newscore=scorer.score_events(new,truth[vid])
            oldmatched={x['gt_line'] for x in oldscore['matches']};newmatched={x['gt_line'] for x in newscore['matches']}
            comparison.append(dict(video_id=vid,angle=v['angle'],baseline=oldscore,candidate=newscore,
                                   recovered_gt_lines=sorted(newmatched-oldmatched),lost_gt_lines=sorted(oldmatched-newmatched)))
            diagnostics[vid]=dict(candidates=candidates,ranking=diag,events=new)
            dump(out/(vid+'_ranking.json'),diagnostics[vid])
            for dest,events in [(all_old,baseline),(all_new,new)]:
                dest.extend(dict(video_id=vid,**{k:e[k] for k in ['frame_id','x','y']}) for e in events)
        result={'scope':p['scope'],'protocol_sha256':sha(EXP/'protocol.json'),'comparison':comparison,'checks':checks,'gpu_inference':False,'full_fps_measured':False}
        for name in ['baseline','candidate']:
            per_angle=[]
            for angle in scorer.ANGLES:
                rs=[x[name] for x in comparison if x['angle']==angle]
                per_angle.append(dict(angle=angle,**scorer.prf(sum(x['tp'] for x in rs),sum(x['fp'] for x in rs),sum(x['fn'] for x in rs))))
            result[name]=dict(per_angle=per_angle,accuracy_out_of_75=sum(25*x['f1'] for x in per_angle),
                              tp=sum(x[name]['tp'] for x in comparison),fp=sum(x[name]['fp'] for x in comparison),fn=sum(x[name]['fn'] for x in comparison))
        assert (result['baseline']['tp'],result['baseline']['fp'],result['baseline']['fn'])==(72,29,20)
        assert abs(result['baseline']['accuracy_out_of_75']-56.26605718861566)<1e-9
        cases=read(ROOT/'experiments/20261002_architecture_review/analysis/fn_compact.json')
        result['eight_case_audit']=[]
        for c in cases:
            if c['id'] not in p['audit_cases']:continue
            vid=c['video_id'];valid=[g for g in truth[vid] if g['valid']]
            target=next(g for g in valid if g['frame_id']==c['frame_id'])
            row=next(x for x in comparison if x['video_id']==vid)
            evidence={x['frame_id']:x for x in diagnostics[vid]['ranking']['evidence']}
            nearby=[x for x in evidence.values() if abs(x['frame_id']-c['frame_id'])<=1]
            blockers=[evidence[b['frame_id']] for b in c.get('blockers',[]) if b['frame_id'] in evidence]
            result['eight_case_audit'].append(dict(case=c['id'],video_id=vid,gt_frame=c['frame_id'],
                                                  recovered=target['_line'] in row['recovered_gt_lines'],nearby_candidate_evidence=nearby,old_blockers=blockers))
        for name,data in [('baseline_predictions.jsonl',all_old),('predictions.jsonl',all_new)]:
            (out/name).write_text(''.join(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n' for x in data),encoding='utf-8',newline='\n')
        result['decision']='GPU full-flow preparation only if accuracy improves; no adoption from cached public diagnostic'
        dump(out/'comparison.json',result)
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=read(out/'run_status.json')['started_at'],finished_at=now(),elapsed_seconds=time.perf_counter()-start,
                                       videos=len(videos),frames=sum(v['n_frames'] for v in videos),gpu_inference=False,full_fps_measured=False,comparison_sha256=sha(out/'comparison.json')))
        dump(EXP/'analysis/result_receipt.json',dict(baseline=result['baseline'],candidate=result['candidate'],eight_case_audit=result['eight_case_audit'],checks=checks,
                                                   run_status=read(out/'run_status.json'),protocol_sha256=result['protocol_sha256'],source_hashes=p['source_hashes'],prediction_sha256=sha(out/'predictions.jsonl')))
        print(json.dumps({k:result[k] for k in ['baseline','candidate','eight_case_audit']},ensure_ascii=False))
    except Exception as exc:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,finished_at=now(),error=repr(exc)));raise

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['freeze','replay']);args=parser.parse_args()
    freeze() if args.action=='freeze' else replay()
