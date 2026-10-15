"""Six temporary game-grouped fits calibrate a safer policy for unchanged G1 RF."""
import argparse, datetime, hashlib, json, os, pathlib, sys, time
import numpy as np
from joblib import dump
from sklearn.ensemble import RandomForestClassifier

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_scene_gate_v1.forest import Forest,GateState
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        protocol=read(a.protocol); original=read(a.original/'train_protocol.json'); final=read(a.trained/'training_report.json')
        model=a.trained/'scene_gate_v1.npz'; assert sha(model)==protocol['final_image_model_sha256']==final['model_sha256']
        files=[a.protocol,a.full/'features.npz',a.full/'rows.jsonl',a.original/'features.npz',a.original/'rows.jsonl',model,pathlib.Path(__file__)]
        hashes={str(p):sha(p) for p in files}; save(a.output/'frozen_inputs.json',hashes)
        rows=[json.loads(s) for s in (a.full/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
        X=np.load(a.full/'features.npz')['X']; games=np.asarray([r['game'] for r in rows]); y=np.asarray([r['label'] for r in rows],int)
        fitrows=[json.loads(s) for s in (a.original/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
        fitX=np.load(a.original/'features.npz')['X']; fity=np.asarray([r['label'] for r in fitrows],int)
        fitgames=np.asarray([r['game'] for r in fitrows]); isfit=np.asarray([r['subset']=='fit' for r in fitrows])
        ordered=sorted(original['fit_games'],key=lambda g:hashlib.sha256(('safe_gate_fold_20261015|'+g).encode()).hexdigest())
        assert len(ordered)==18 and set(ordered).isdisjoint(original['calibration_games'])
        scores=np.full(len(rows),np.nan); assigned=np.zeros(len(rows),int); folds=[]; start=time.perf_counter()
        for fold in range(6):
            excluded=ordered[fold*3:(fold+1)*3]; train_mask=isfit & ~np.isin(fitgames,excluded); predict_mask=np.isin(games,excluded)
            assert set(fitgames[train_mask]).isdisjoint(set(games[predict_mask]))
            t=time.perf_counter(); clf=RandomForestClassifier(**original['model_spec']); clf.fit(fitX[train_mask],fity[train_mask])
            assert clf.classes_.tolist()==[0,1]
            scores[predict_mask]=clf.predict_proba(X[predict_mask])[:,1]; assigned[predict_mask]+=1
            checkpoint=a.output/f'calibration_fold_{fold+1}.joblib'; dump(clf,checkpoint,compress=3)
            folds.append({'fold':fold+1,'excluded_games':excluded,'fit_games':sorted(set(fitgames[train_mask])),
                'fit_samples':int(train_mask.sum()),'out_of_game_frames':int(predict_mask.sum()),
                'sec':time.perf_counter()-t,'checkpoint':str(checkpoint),'checkpoint_sha256':sha(checkpoint)})
            save(a.output/'fold_progress.json',folds); print('crossfit',fold+1,'/6',excluded,flush=True)
        cal=np.isin(games,original['calibration_games']); scores[cal]=Forest(model).predict_live(X[cal]); assigned[cal]+=1
        assert len(rows)==36000 and np.all(assigned==1) and np.isfinite(scores).all()
        def allowed(threshold):
            mask=[]; current=None; state=None
            for r,p in zip(rows,scores):
                if r['video_id']!=current: current=r['video_id']; state=GateState(threshold,3)
                mask.append(state.update(float(p)))
            return np.asarray(mask,bool)
        def summary(threshold):
            emit=allowed(threshold); result={}
            for game in sorted(set(games)):
                take=games==game; pos=take & (y>0); neg=take & (y==0)
                result[game]={'positive_frames':int(pos.sum()),'closed_positive_frames':int((pos & ~emit).sum()),
                    'empty_frames':int(neg.sum()),'closed_empty_frames':int((neg & ~emit).sum())}
            return {'threshold':threshold,'closed_positive_frames':int(((y>0)&~emit).sum()),
                'closed_empty_frames':int(((y==0)&~emit).sum()),'games':result}
        candidates=np.arange(0,final['threshold']+.000001,.005); lo=0; hi=len(candidates)-1
        while lo<hi:
            mid=(lo+hi+1)//2
            if np.any((y>0)&~allowed(float(candidates[mid]))): hi=mid-1
            else: lo=mid
        threshold=float(candidates[lo]); after=summary(threshold); assert after['closed_positive_frames']==0
        policy={'version':'crossfit_zero_positive_closure_v1','threshold':threshold,'close_after':3,
            'image_model_sha256':sha(model),'image_model_unchanged':True,'runtime_label':'G2_safe_output_gate',
            'selection':'maximum threshold <= G1 .52 with zero closed positive frames on train-only out-of-game predictions',
            'temporary_calibration_fits':6,'final_model_new_fits':0,'dev_used_for_selection':False,'holdout_accessed':False}
        save(a.output/'gate_policy.json',policy)
        report={'protocol':protocol,'folds':folds,'threshold':threshold,'close_after':3,'original_threshold':final['threshold'],
            'final_model_new_fits':0,'temporary_crossfit_fits':6,'detector_fits':0,
            'scored_frames':len(rows),'positive_frames':int(y.sum()),'empty_frames':int((y==0).sum()),
            'G1_policy_on_out_of_fit_scores':summary(final['threshold']),'G2_policy_on_out_of_fit_scores':after,
            'crossfit_and_calibration_sec':time.perf_counter()-start,
            'dev_used_for_selection':False,'holdout_accessed':False,'new_policy_sha256':sha(a.output/'gate_policy.json')}
        save(a.output/'calibration_report.json',report)
        np.savez_compressed(a.output/'out_of_fit_scores.npz',scores=scores)
        assert all(sha(pathlib.Path(p))==h for p,h in hashes.items())
        print(json.dumps({k:v for k,v in report.items() if k not in ['protocol','folds','G1_policy_on_out_of_fit_scores','G2_policy_on_out_of_fit_scores']},ensure_ascii=False,indent=2),flush=True)
        print('G1→G2 out-of-fit closed positive',report['G1_policy_on_out_of_fit_scores']['closed_positive_frames'],'→',after['closed_positive_frames'],
            'empty',report['G1_policy_on_out_of_fit_scores']['closed_empty_frames'],'→',after['closed_empty_frames'],flush=True)
        proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','original','full','trained','protocol','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
