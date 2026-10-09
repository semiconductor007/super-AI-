"""Same-track guard ablation; refuse to invent missing cached pose queries."""
import argparse
import ast
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace,ModuleType
import numpy as np
from compare_cached import ROOT,EXP,read,w,verify_scope,save

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m;spec.loader.exec_module(m);return m

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--mirror',type=Path,required=True)
    ap.add_argument('--output',default='same_track_window_guard_ablation.json');a=ap.parse_args()
    if Path(a.output).name!=a.output:raise ValueError('Output must be a filename')
    meta,rows,_=verify_scope(read(EXP/'analysis/five_window_contract.json'))
    scorer=w.load_scorer(a.mirror)
    gt=w.gate.load_external_gt(EXP/'analysis/five_window_GT.jsonl',meta,scorer,False)
    receipt=read(EXP/'analysis/result_receipt_guard_full_v1.json')
    def verified(p):
        assert w.gate.sha(p)==receipt['files'][p.relative_to(ROOT).as_posix()]['sha256']
        return p
    p=ModuleType('participant');p.__path__=[];sys.modules['participant']=p
    bounce=load('participant.bounce_events',a.mirror/'participant/pingpang/participant/bounce_events.py')
    event_module=load('replay_events',ROOT/'participant/pingpang/participant/table_contact_v2/events.py')
    scheduling=load('replay_scheduling',ROOT/'participant/pingpang/participant/contact_lazy_v3/scheduling.py')
    wrist_path=ROOT/'participant/pingpang/participant/table_contact_v2/wrists.py'
    tree=ast.parse(wrist_path.read_text(encoding='utf-8'))
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='WristFilter')
    method=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='filter_with_poses')
    ns={'np':np};exec(compile(ast.Module(body=[method],type_ignores=[]),str(wrist_path),'exec'),ns)
    wrists=SimpleNamespace(config=read(ROOT/'participant/pingpang/participant/configs/table_contact_v2.json')['pose'])
    reports={}
    for arm in ('trained_guard','official_guard'):
        by_video={}
        for vid in meta:
            base=EXP/f'runs/guard_full_v1/{arm}_external/diagnostics'
            saved=read(verified(base/f'{vid}_events.json'));d=saved['diagnostics']
            track=[json.loads(s) for s in verified(base/f'{vid}_track.jsonl').read_text().splitlines()]
            t=np.array([[r['frame_id'],r['x'] if r['visible'] else np.nan,r['y'] if r['visible'] else np.nan,r['confidence']] for r in track])
            poses={int(k):v for k,v in d['candidate_filter']['poses'].items()}
            def replay(bounds):
                candidates=[]
                def capture(c):candidates.extend(c);return c,{}
                event_module.detect_events(t,bounds,'independent_wrists',capture)
                # Greedy temporal NMS cannot couple disconnected conflict
                # components. Keep every component touching the scoring context,
                # including its entire chain outside the context. This is not
                # naive clipping, which could alter suppression at a boundary.
                gap=bounce.BounceConfig().min_gap;components=[]
                for c in sorted(candidates,key=lambda r:r['frame_id']):
                    if not components or c['frame_id']-components[-1][-1]['frame_id']>=gap:
                        components.append([])
                    components[-1].append(c)
                lo,hi=rows[vid]['reviewed_frame_range']
                candidates=[c for component in components if any(lo<=p['frame_id']<hi for p in component) for c in component]
                missing=set()
                def infer(batch):
                    required={r['frame_id'] for r in batch};missing.update(required-set(poses))
                    return {f:poses[f] for f in required if f in poses}
                def classify(c,ps):
                    if c['frame_id'] not in ps:raise LookupError('Missing actual GPU pose decision')
                    kept,detail=ns['filter_with_poses'](wrists,[c],ps,(1920,1080))
                    return bool(kept),detail['evidence'][0]
                try:
                    out,_=scheduling.lazy_nms(candidates,infer,classify,4,bounce.BounceConfig().min_gap)
                except LookupError:
                    return dict(status='missing_pose',missing_frames=sorted(missing),metrics=None)
                pred=[dict(e,video_id=vid,_line=i+1) for i,e in enumerate(out)]
                return dict(status='complete',events=out,metrics=w.score_window(pred,gt[vid],rows[vid],scorer))
            on=replay(d['table_bounds'])
            lo,hi=rows[vid]['reviewed_frame_range']
            assert on['status']=='complete' and [e for e in on['events'] if lo<=e['frame_id']<hi]==[e for e in saved['events'] if lo<=e['frame_id']<hi],'Original new-run window replay must be exact'
            off=replay(d['table']['agreement_guard']['original_bounds'])
            by_video[vid]=dict(guarded=on,unguarded=off)
        complete=all(r['unguarded']['status']=='complete' for r in by_video.values())
        pooled={}
        if complete:
            for mode in ('guarded','unguarded'):
                pooled[mode]=scorer.prf(*[sum(r[mode]['metrics'][k] for r in by_video.values()) for k in ('tp','fp','fn')])
        reports[arm]=dict(by_video=by_video,baseline_replay_complete=complete,pooled=pooled or None)
    save(EXP/'analysis'/a.output,dict(status='ok',by_arm=reports,GPU_runs=0,training_runs=0,
        source_sha256=w.gate.sha(Path(__file__)),poses='Only actual new-run cached GPU poses; never default missing to keep',
        limit='Same five development windows, complete NMS conflict components touching context. No independent validation. Missing classified pose aborts replay and leaves metrics null.'))
    print(json.dumps({arm:dict(complete=r['baseline_replay_complete'],pooled=r['pooled'],
        missing={vid:v['unguarded'].get('missing_frames') for vid,v in r['by_video'].items() if v['unguarded']['status']!='complete'}) for arm,r in reports.items()},indent=2))
if __name__=='__main__':main()
