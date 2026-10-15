"""Fit one train-only forest and calibrate conservatively on disjoint training games."""
import argparse, datetime, hashlib, json, os, pathlib, sys, time
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_scene_gate_v1.forest import Forest,GateState
    p=json.loads((a.prepared/'train_protocol.json').read_text(encoding='utf-8'))
    audit=json.loads(a.audit.read_text(encoding='utf-8'))
    assert audit['review_complete'] and audit['weak_label_scope_accepted_for_pilot']
    rows=[json.loads(s) for s in (a.prepared/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
    X=np.load(a.prepared/'features.npz')['X']; y=np.asarray([r['label'] for r in rows],int)
    fit=np.asarray([r['subset']=='fit' for r in rows]); cal=~fit
    assert set(r['game'] for r in rows if r['subset']=='fit').isdisjoint(r['game'] for r in rows if r['subset']=='calibration')
    process={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',process)
    try:
        t=time.perf_counter(); clf=RandomForestClassifier(**p['model_spec']); clf.fit(X[fit],y[fit])
        assert clf.classes_.tolist()==[0,1]
        scores=clf.predict_proba(X[cal])[:,1]
        calrows=[r for r,is_cal in zip(rows,cal) if is_cal]
        positives=y[cal]>0; boxes=np.asarray([r['GT_boxes'] for r in calrows])
        def decisions(threshold):
            state=None; current=None; allowed=[]
            for row,s in zip(calrows,scores):
                if row['video_id']!=current:
                    current=row['video_id']; state=GateState(threshold,3)
                allowed.append(state.update(float(s)))
            return np.asarray(allowed,bool)
        def admissible(threshold):
            allow=decisions(threshold)
            return ((~allow & positives).sum()/positives.sum()<=.001 and boxes[~allow].sum()/boxes.sum()<=.001)
        candidates=np.arange(0,1.000001,.005); lo=0; hi=len(candidates)-1
        while lo<hi:
            mid=(lo+hi+1)//2
            if admissible(float(candidates[mid])): lo=mid
            else: hi=mid-1
        threshold=float(candidates[lo]); allowed=decisions(threshold)
        left=[]; right=[]; feature=[]; thresholds=[]; prob=[]; roots=[]; offset=0
        for estimator in clf.estimators_:
            tree=estimator.tree_; roots.append(offset)
            left.extend(np.where(tree.children_left>=0,tree.children_left+offset,-1).tolist())
            right.extend(np.where(tree.children_right>=0,tree.children_right+offset,-1).tolist())
            feature.extend(tree.feature.tolist()); thresholds.extend(tree.threshold.tolist())
            value=tree.value[:,0,:]; prob.extend((value[:,1]/value.sum(axis=1)).tolist()); offset+=tree.node_count
        model=a.output/'scene_gate_v1.npz'
        np.savez_compressed(model,roots=np.asarray(roots,np.int32),left=np.asarray(left,np.int32),right=np.asarray(right,np.int32),
            feature=np.asarray(feature,np.int16),thresholds=np.asarray(thresholds,np.float64),prob=np.asarray(prob,np.float64),
            feature_count=X.shape[1],max_depth=max(t.get_depth() for t in clf.estimators_),close_threshold=threshold,
            close_after=3,feature_version=p['feature_version'])
        portable=Forest(model); portable_scores=portable.predict_live(X[cal])
        delta=float(np.max(np.abs(portable_scores-scores)))
        assert delta<1e-12,delta
        report={'model':'RandomForestClassifier1.3.2, portable NumPy exported trees','model_spec':p['model_spec'],
            'seed':20261015,'classifier_training_runs':1,'epochs':'not applicable to random forest',
            'fit_games':p['fit_games'],'calibration_games':p['calibration_games'],
            'fit_samples':int(fit.sum()),'calibration_samples':int(cal.sum()),
            'threshold':threshold,'close_after':3,'calibration_positive_frames':int(positives.sum()),
            'calibration_closed_positive_frames':int((~allowed & positives).sum()),
            'calibration_closed_GT_boxes':int(boxes[~allowed].sum()),'calibration_GT_boxes':int(boxes.sum()),
            'calibration_empty_frames':int((~positives).sum()),'calibration_closed_empty_frames':int((~allowed & ~positives).sum()),
            'portable_max_abs_probability_difference':delta,'train_calibration_sec':time.perf_counter()-t,
            'dev_used_for_fit_or_threshold':False,'holdout_accessed':False,'model_sha256':sha(model),
            'input_hashes':{str(f):sha(f) for f in [a.prepared/'train_protocol.json',a.prepared/'features.npz',a.prepared/'rows.jsonl',a.audit,pathlib.Path(__file__)]}}
        save(a.output/'training_report.json',report)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True); process['exit_code']=0
    except BaseException:
        process['exit_code']=1; raise
    finally:
        process['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',process)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); ap=argparse.ArgumentParser()
    for n in ['task-root','prepared','audit','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
