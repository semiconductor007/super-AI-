"""Same event rules/table cache on pretrained and fine-tuned ball trajectories."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_architecture_review';DATA=ROOT/'participant/pingpang/public_data'
sys.path.insert(0,str(ROOT/'participant/pingpang'));sys.path.insert(0,str(ROOT/'experiments/blurball_20260929/code/scoring'))
from participant.bounce_events import BounceConfig,_remove_isolated,_segments
from participant.table_contact_v2.events import detect_events
from score import score_events,load_events,prf
def read(p):return json.loads(p.read_text())
def main():
    target=EXP/'analysis/cached_model_comparison.json';assert not target.exists()
    original=ROOT/'experiments/blurball_20260929/code/blurball_runtime/inference.py';packaged=ROOT/'participant/pingpang/participant/blurball_runtime/inference.py'
    assert original.read_bytes()==packaged.read_bytes(),'Different detector runtime invalidates this simple comparison'
    videos=read(DATA/'manifest.json')['videos'];gt=load_events(DATA/'gt_public.jsonl',{v['video_id']:v for v in videos},ground_truth=True)
    folders=dict(initial=ROOT/'experiments/blurball_20260929/run_robust',finetuned=ROOT/'experiments/20261002_sg_timefit/runs/full_control/outputs')
    results={};rows=[]
    for name,folder in folders.items():
        for v in videos:
            vid=v['video_id'];raw=[json.loads(s) for s in (folder/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
            a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
            b=np.column_stack((a,np.ones(len(a))));b=b[np.isfinite(b).all(1)&(b[:,3]>=.25)];b,_=_remove_isolated(b,BounceConfig());seg,_=_segments(b,BounceConfig())
            windows=[dict(frame_id=int(p[0]),x=float(p[1]),y=float(p[2])) for s in seg for p in s[2:-2] if p[5]]
            bounds=read(folders['finetuned']/'diagnostics'/f'{vid}_events.json')['diagnostics']['table_bounds']
            stages={'window_eligible':windows}
            for mode in ('baseline','independent_sides'):
                captured=[]
                def capture(c):captured.extend(c);return c,{}
                final,_=detect_events(a,bounds,mode,capture)
                stages[mode+'_candidates']=captured;stages[mode+'_nms_no_wrist']=final
            for stage,events in stages.items():
                score=score_events(events,gt[vid]);rows.append(dict(model=name,video_id=vid,angle=v['angle'],stage=stage,**{k:score[k] for k in ('tp','fp','fn','predictions')}))
        result={}
        for stage in stages:
            rs=[r for r in rows if r['model']==name and r['stage']==stage];angles=[]
            for angle in ('0度','45度','90度'):
                sub=[r for r in rs if r['angle']==angle];tp=sum(r['tp'] for r in sub);fp=sum(r['fp'] for r in sub);fn=sum(r['fn'] for r in sub)
                angles.append(dict(angle=angle,**prf(tp,fp,fn)))
            result[stage]=dict(tp=sum(r['tp'] for r in rs),fp=sum(r['fp'] for r in rs),fn=sum(r['fn'] for r in rs),accuracy=sum(25*r['f1'] for r in angles),per_angle=angles)
        results[name]=result
    output=dict(runtime_sha256=hashlib.sha256(packaged.read_bytes()).hexdigest(),scope='CPU historical-cache audit, same table bounds and rules; no wrist model in either side. Not a full common-session paired detector run or adoption decision.',parameters='step1 threshold0.7 batch4 fp16 in both original full runs',results=results,per_video=rows)
    target.write_text(json.dumps(output,ensure_ascii=False,indent=2));print(json.dumps(results,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
