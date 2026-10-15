"""Frozen A/B trials plus observational C1 diagnosis, using only prior detector cache."""
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys
import numpy as np
import standard_metrics as diag

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(diag.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.task_root=a.task_root.resolve(); a.output=a.output.resolve(); a.output.mkdir(parents=True,exist_ok=False)
    src=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(a.task_root))
    from core.types import VideoMeta
    from validate import validate_predictions
    from participant.bb_low_recovery_v1.solution import DiagnosticSolution,Solution as Recovery
    from participant.bb_ocsort_v1.solution import Solution as OCSolution
    from check_runtime import load_upstream
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev' and manifest['counts']['frames']==6750 and manifest['counts']['videos']==9
    lowcfg=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8'))
    occfg=json.loads((a.task_root/'participant/configs/bb_ocsort_v1.json').read_text(encoding='utf-8'))
    assert lowcfg['recovery_max_gap']==3 and lowcfg['recovery_min_iou']==.5
    assert occfg['tracker']==dict(det_thresh=.6,max_age=30,min_hits=3,iou_threshold=.3,delta_t=3,asso_func='iou',inertia=.2,use_byte=False)
    cache=a.cache_run/'detections.jsonl'
    assert sha(cache)=='5c9c28e6582f365de8ce7f1f96ad571a43c6d4aa83766762d390d0a89b74bdea'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.upstream,text=True).strip()=='8462e7e729a93ccd3bd995c0a79a890336cb3a0b'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.trackeval,text=True).strip()=='12c8791b303e0a0b50f753af204249e622d0281a'
    prior=json.loads((a.cache_run/'protocol.json').read_text(encoding='utf-8'))
    for f,h in prior['hashes_before'].items(): assert sha(pathlib.Path(f))==h,('Previous asset changed',f)
    files=[*src.glob('*.py'),*a.task_root.glob('participant/bb_low_recovery_v1/*'),*a.task_root.glob('participant/bb_ocsort_v1/*'),
        *a.task_root.glob('participant/configs/bb_low_recovery_v1.json'),*a.task_root.glob('participant/configs/bb_ocsort_v1.json'),
        a.input/'manifest.json',a.input/'gt.jsonl',cache,a.cache_run/'output/predictions.jsonl',
        a.prior_analysis/'B0_replay_predictions.jsonl',a.previous_run/'newly_missed.jsonl',
        a.task_root.parents[1]/'experiments/20261015_basketball_fn_ablation/code/evaluate.py']
    hashes={str(p.resolve()):sha(p) for p in files if p.is_file()}
    protocol={'frozen_at':datetime.datetime.now().astimezone().isoformat(),
        'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.task_root,text=True).strip(),
        'A_config':lowcfg,'B_config':occfg,'hashes':hashes,'OC_SORT_commit':'8462e7e729a93ccd3bd995c0a79a890336cb3a0b',
        'A_hypothesis':'Only allow mutually unique .5-IoU unmatched low detections to reactivate old Lost tracks within3frames; never lower birth .7',
        'B_hypothesis':'Independent pinned mature motion tracker with default parameters and det_thresh .6; no BYTE or A combination',
        'scope':'Dev9/5games only; no training, detector rerun, holdout, ReID, GMC, gate or parameter sweep',
        'metric':'Standard pinned TrackEval, NOT official custom score; cached timings are not inference speed'}
    save(a.output/'protocol.json',protocol)
    process={'pid':os.getpid(),'started_at':protocol['frozen_at'],'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',process)
    try:
        with (a.output/'integrity_before.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        subprocess.run([sys.executable,str(src/'check_runtime.py'),'--task-root',str(a.task_root),'--upstream',str(a.upstream)],check=True)
        records=diag.rows(cache)
        assert [(r['video_id'],r['frame_id']) for r in records]==[(v['video_id'],f) for v in manifest['videos'] for f in range(v['n_frames'])]
        metas={v['video_id']:VideoMeta.from_entry(v) for v in manifest['videos']}
        class Detector:
            def detect(self,image): return self.dets.copy()
        paths={}; reports={}; recovery_events=0; upstream_frames=0
        Upstream=load_upstream(a.upstream)
        for name,cls,config in [('D_C1',DiagnosticSolution,lowcfg),('A_recovery',Recovery,lowcfg),('B_OCSORT',OCSolution,occfg)]:
            folder=a.output/name; folder.mkdir(); pred=folder/'predictions.jsonl'; paths[name]=pred
            sol=cls(); sol.config=config; sol.det=Detector(); current=None
            with pred.open('x',encoding='utf-8') as p,(folder/'trace.jsonl').open('x',encoding='utf-8') as t:
                for i,r in enumerate(records):
                    vid=r['video_id']; fid=r['frame_id']; meta=metas[vid]
                    if vid!=current:
                        sol.reset(meta); current=vid; image=np.zeros((meta.height,meta.width,3),np.uint8)
                        if name=='B_OCSORT': upstream=Upstream(**occfg['tracker'])
                    sol.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5)
                    tracks=sol.process_frame(image,{'frame_id':fid})
                    if name=='B_OCSORT':
                        expected=upstream.update(sol.det.dets.copy(),(meta.height,meta.width),(meta.height,meta.width))
                        assert np.array_equal(expected,sol.last_raw),(vid,fid,'upstream OC-SORT mismatch')
                        upstream_frames+=1
                    else:
                        t.write(json.dumps({'video_id':vid,'frame_id':fid,**sol.last_debug},ensure_ascii=False)+'\n')
                        if name=='A_recovery': recovery_events+=len(sol.last_debug['recovery_events'])
                    for track in tracks: p.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
                    if (i+1)%750==0: print(name,i+1,'frames',flush=True)
            reports[name]=validate_predictions(pred,list(metas.values()))
            assert reports[name]['n_errors']==reports[name]['n_warnings']==0
            save(folder/'run_status.json',{'status':'ok','frames':6750,'mode':'cache replay only','schema':reports[name],
                'prediction_sha256':sha(pred),'trace_sha256':sha(folder/'trace.jsonl')})
            if name=='D_C1':
                assert pred.read_bytes()==(a.cache_run/'output/predictions.jsonl').read_bytes()
                from diagnose_pool import run_diagnosis
                run_diagnosis(a.output,a.previous_run,cache)
        assert upstream_frames==6750
        save(a.output/'replay_verification.json',{'D_C1_byte_identical_to_previous_full_C1':True,
            'OC_SORT_raw_arrays_equal_unmodified_upstream_all_frames':upstream_frames,
            'recovery_events':recovery_events,'schema':reports})
        paths={'B0':a.prior_analysis/'B0_replay_predictions.jsonl','C1':paths['D_C1'],
            'A_recovery':paths['A_recovery'],'B_OCSORT':paths['B_OCSORT']}
        from score import main as score
        score(a,paths,manifest)
        changes=[f for f,h in hashes.items() if sha(pathlib.Path(f))!=h]; assert not changes,changes
        with (a.output/'integrity_after.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        save(a.output/'verification.json',{'frozen_assets_changed':changes,'integrity_before_after_passed':True})
        process['exit_code']=0
    except BaseException:
        process['exit_code']=1; raise
    finally:
        process['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',process)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); ap=argparse.ArgumentParser()
    for n in ['task-root','input','cache-run','prior-analysis','previous-run','upstream','trackeval','output']:
        ap.add_argument('--'+n,required=True,type=pathlib.Path)
    main(ap.parse_args())
