"""One fixed linear structural model plus six train-only grouped calibration fits."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys, time
import numpy as np
from joblib import dump
from sklearn.svm import LinearSVC

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_scene_confirm_v1.features import structure,FEATURE_VERSION
    from participant.bb_scene_confirm_v1.linear import Linear,ConfirmState
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        proto=read(a.protocol); cross=read(a.crossfit/'calibration_report.json'); assert cross['temporary_crossfit_fits']==6
        files=[a.protocol,a.crossfit/'out_of_fit_scores.npz',a.crossfit/'calibration_report.json',a.full/'features.npz',a.full/'rows.jsonl',a.original/'features.npz',a.original/'rows.jsonl',pathlib.Path(__file__),
            a.task_root/'participant/bb_scene_confirm_v1/features.py']
        hashes={str(p):sha(p) for p in files}; save(a.output/'frozen_inputs.json',hashes)
        rows=[json.loads(s) for s in (a.full/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
        X=structure(np.load(a.full/'features.npz')['X']); y=np.asarray([r['label'] for r in rows],int); games=np.asarray([r['game'] for r in rows])
        rf=np.load(a.crossfit/'out_of_fit_scores.npz')['scores']; assert len(rf)==len(rows)==36000
        fr=[json.loads(s) for s in (a.original/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
        fX=structure(np.load(a.original/'features.npz')['X']); fy=np.asarray([r['label'] for r in fr],int)
        fg=np.asarray([r['game'] for r in fr]); fit=np.asarray([r['subset']=='fit' for r in fr]); margins=np.full(len(rows),np.nan)
        folds=[]; start=time.perf_counter()
        for fold in cross['folds']:
            take=fit & ~np.isin(fg,fold['excluded_games']); excluded=np.isin(games,fold['excluded_games'])
            model=LinearSVC(**proto['model_spec']); model.fit(fX[take],fy[take]); assert model.n_iter_<proto['model_spec']['max_iter']
            margins[excluded]=model.decision_function(X[excluded]); path=a.output/f'structural_fold_{fold["fold"]}.joblib'; dump(model,path,compress=3)
            folds.append({'fold':fold['fold'],'excluded_games':fold['excluded_games'],'train_samples':int(take.sum()),'n_iter':int(model.n_iter_),'checkpoint':str(path),'sha256':sha(path)})
            save(a.output/'fold_progress.json',folds); print('structural crossfit',fold['fold'],'/6',flush=True)
        final=LinearSVC(**proto['model_spec']); final.fit(fX[fit],fy[fit]); assert final.n_iter_<proto['model_spec']['max_iter']
        cal=np.asarray([r['subset']=='calibration' for r in rows]); margins[cal]=final.decision_function(X[cal]); assert np.isfinite(margins).all()
        # Every possible closed-positive frame needs a full three-frame RF-low window.
        windows=collections.deque(maxlen=3); current=None; limits=[]
        for r,p,m in zip(rows,rf,margins):
            if r['video_id']!=current: windows.clear(); current=r['video_id']
            windows.append((p,m))
            if r['label'] and len(windows)==3 and all(q[0]<.52 for q in windows): limits.append(max(q[1] for q in windows))
        assert limits
        threshold=float(np.floor(min(limits)/.01)*.01)
        def summary(th):
            allowed=[]; current=None
            for r,p,m in zip(rows,rf,margins):
                if r['video_id']!=current: current=r['video_id']; state=ConfirmState(th)
                allowed.append(state.update(float(p),float(m)))
            allowed=np.asarray(allowed,bool); result={}
            for game in sorted(set(games)):
                take=games==game; positive=take&(y>0); empty=take&(y==0)
                result[game]={'positive_frames':int(positive.sum()),'closed_positive_frames':int((positive&~allowed).sum()),'empty_frames':int(empty.sum()),'closed_empty_frames':int((empty&~allowed).sum())}
            return {'closed_positive_frames':int(((y>0)&~allowed).sum()),'closed_empty_frames':int(((y==0)&~allowed).sum()),'games':result}
        result=summary(threshold); assert result['closed_positive_frames']==0
        assert summary(threshold+.01)['closed_positive_frames']>0,'threshold must be maximal on the fixed grid'
        model_path=a.output/'scene_confirm_v1.npz'
        np.savez_compressed(model_path,coef=final.coef_.reshape(444),intercept=float(final.intercept_[0]),close_threshold=threshold,feature_version=FEATURE_VERSION)
        portable=Linear(model_path); delta=float(np.max(np.abs(portable.predict_margin(fX)-final.decision_function(fX)))); assert delta<1e-12
        policy={'version':'RF_gray_structure_consensus_v1','threshold':threshold,'rf_threshold':.52,'close_after':3,
            'model_sha256':sha(model_path),'image_model_sha256':'241a2a2ec0afa09da1ef7ec36333375c58509848471b71ba647b8675f76952ab',
            'dev_used_for_selection':False,'holdout_accessed':False,'runtime_label':'G3_structure_confirm'}
        save(a.output/'structural_policy.json',policy)
        report={'model_spec':proto['model_spec'],'features':FEATURE_VERSION,'seed':20261015,
            'final_structural_model_fits':1,'temporary_structural_fits':6,'temporary_RF_fits_prior_step':6,'detector_fits':0,
            'fit_samples':int(fit.sum()),'fit_games':sorted(set(fg[fit])),'calibration_frames':int(cal.sum()),'out_of_fit_frames':len(rows),
            'threshold':threshold,'minimum_positive_window_max_margin':float(min(limits)),
            'G1_RF_out_of_fit':cross['G1_policy_on_out_of_fit_scores'],'G3_consensus_out_of_fit':result,
            'portable_max_abs_margin_difference':delta,'training_calibration_sec':time.perf_counter()-start,
            'final_n_iter':int(final.n_iter_),'folds':folds,'model_sha256':sha(model_path),
            'new_policy_sha256':sha(a.output/'structural_policy.json'),'dev_used_for_selection':False,'holdout_accessed':False}
        save(a.output/'training_report.json',report); np.savez_compressed(a.output/'out_of_fit_margins.npz',margins=margins)
        assert all(sha(pathlib.Path(p))==h for p,h in hashes.items())
        print('G3 threshold',threshold,'closed positive',result['closed_positive_frames'],'empty',result['closed_empty_frames'],flush=True)
        print('portable delta',delta,'sec',report['training_calibration_sec'],flush=True); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','protocol','original','full','crossfit','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
