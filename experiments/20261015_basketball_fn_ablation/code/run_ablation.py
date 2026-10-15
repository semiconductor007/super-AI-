"""Freeze two single-factor variants before dev scoring and replay the identical detections."""
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys, traceback
import numpy as np
import standard_metrics as diag

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,data): p.write_text(json.dumps(diag.plain(data),ensure_ascii=False,indent=2),encoding='utf-8')
def state_record(tracker):
    return [[{'id':int(t.track_id),'state':int(t.state),'activated':bool(t.is_activated),
        'frame':int(t.frame_id),'start':int(t.start_frame),'score':float(t.score),
        'mean':t.mean.tolist(),'covariance':t.covariance.tolist()} for t in group]
        for group in [tracker.tracked_stracks,tracker.lost_stracks,tracker.removed_stracks]]

def main(a):
    out=a.output; task=a.task_root.resolve(); src=pathlib.Path(__file__).resolve().parent
    out.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(task))
    from core.types import VideoMeta
    from validate import validate_predictions
    from participant.bb_tracker_ablation_v1.solution import ReferenceSolution,RawBoxSolution,LowerBirthSolution
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev' and manifest['counts']['frames']==6750
    assert manifest['counts']['videos']==9
    cfg=json.loads((task/'participant/configs/bb_tracker_ablation_v1.json').read_text(encoding='utf-8'))
    assert cfg['variants']=={'reference':{'new_track_thresh':.7,'output_box':'kalman'},
        'raw_box':{'new_track_thresh':.7,'output_box':'raw_detection'},'lower_birth':{'new_track_thresh':.6,'output_box':'kalman'}}
    prior=json.loads((a.cache_run/'protocol.json').read_text(encoding='utf-8'))
    for f,h in prior['hashes_before'].items():
        assert sha(pathlib.Path(f))==h,('Prior frozen asset changed',f)
    cache=a.cache_run/'detections.jsonl'
    previous=json.loads((a.prior_analysis/'replay_verification.json').read_text(encoding='utf-8'))
    assert previous['hashes'][str(cache)]==sha(cache)
    code=[*src.glob('*.py'),*task.glob('participant/bb_tracker_ablation_v1/*'),
        task/'participant/configs/bb_tracker_ablation_v1.json',a.input/'manifest.json',a.input/'gt.jsonl',cache,
        a.prior_analysis/'B0_replay_predictions.jsonl',a.cache_run/'output/predictions.jsonl']
    hashes={str(p.resolve()):sha(p) for p in code if p.is_file()}
    protocol={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=task,text=True).strip(),
        'scope':'User steps 1/2 only; 9 dev videos; no training/holdout/inference/scene gate/combined variant',
        'config':cfg,'hashes':hashes,'reuse_protocol':str(a.cache_run/'protocol.json'),
        'variant_names':{'C1':'reference','R1_raw':'raw_box','T1_birth06':'lower_birth'},
        'metric':'Pinned TrackEval standard CLEAR/Identity IoU .5; NOT official score',
        'FN_note':'2099 is net: newly missed minus recovered; compare exact GT matching masks',
        'cache_note':'Cache is AFTER .35 threshold/NMS/top12; cannot distinguish raw model miss from filtering',
        'timing':'Cache-only tracking and diagnostics, not full inference FPS'}
    save(out/'protocol.json',protocol)
    proc={'pid':os.getpid(),'started_at':protocol['frozen_at'],'command':[sys.executable,*sys.argv]}
    save(out/'process.json',proc)
    try:
        with (out/'integrity_before.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(task/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        subprocess.run([sys.executable,str(src/'check_runtime.py'),'--task-root',str(task)],check=True)
        records=diag.rows(cache)
        expected=[(v['video_id'],f) for v in manifest['videos'] for f in range(v['n_frames'])]
        assert [(r['video_id'],r['frame_id']) for r in records]==expected
        metas={v['video_id']:VideoMeta.from_entry(v) for v in manifest['videos']}
        class Detector:
            def detect(self,image): return self.dets.copy()
        paths={}; signatures={}; state_hashes={}; reports={}
        for name,cls in [('C1',ReferenceSolution),('R1_raw',RawBoxSolution),('T1_birth06',LowerBirthSolution)]:
            run=out/name; run.mkdir(); pred=run/'predictions.jsonl'; paths[name]=pred
            candidate=cls(); candidate.config=cfg; candidate.det=Detector(); current=None
            identity_hash=hashlib.sha256(); state_hash=hashlib.sha256()
            with pred.open('x',encoding='utf-8') as p,(run/'trace.jsonl').open('x',encoding='utf-8') as trace:
                for i,r in enumerate(records):
                    vid=r['video_id']; fid=r['frame_id']
                    if vid!=current:
                        candidate.reset(metas[vid]); current=vid
                        image=np.zeros((metas[vid].height,metas[vid].width,3),np.uint8)
                    candidate.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5)
                    assert len(candidate.det.dets)<=12
                    tracks=candidate.process_frame(image,{'frame_id':fid})
                    identity_hash.update(json.dumps([vid,fid,[x.track_id for x in tracks]],ensure_ascii=False).encode('utf-8'))
                    state_hash.update(json.dumps(state_record(candidate.tracker),ensure_ascii=False).encode('utf-8'))
                    for track in tracks:
                        p.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
                    trace.write(json.dumps({'video_id':vid,'frame_id':fid,**candidate.last_debug},ensure_ascii=False)+'\n')
                    if (i+1)%750==0: print(name,i+1,'frames',flush=True)
            signatures[name]=identity_hash.hexdigest(); state_hashes[name]=state_hash.hexdigest()
            reports[name]=validate_predictions(pred,list(metas.values()))
            assert reports[name]['n_errors']==reports[name]['n_warnings']==0
            save(run/'run_status.json',{'status':'ok','frames':len(records),'mode':'cache replay only',
                'validation':reports[name],'prediction_sha256':sha(pred),'trace_sha256':sha(run/'trace.jsonl')})
        assert paths['C1'].read_bytes()==(a.cache_run/'output/predictions.jsonl').read_bytes()
        assert signatures['C1']==signatures['R1_raw']
        assert state_hashes['C1']==state_hashes['R1_raw']
        replay={'frames':6750,'reference_byte_identical_to_prior_full_C1':True,
            'raw_variant_identical_track_ids_per_frame':True,'raw_variant_identical_all_internal_states':True,
            'raw_bbox_exactly_current_assigned_detection_asserted_every_output':True,
            'identity_sequence_hashes':signatures,'internal_state_hashes':state_hashes,'schema':reports}
        save(out/'replay_verification.json',replay)
        paths={'B0':a.prior_analysis/'B0_replay_predictions.jsonl',**paths}
        from evaluate import evaluate
        evaluate(a,paths,manifest)
        changes=[p for p,h in hashes.items() if sha(pathlib.Path(p))!=h]
        assert not changes,changes
        with (out/'integrity_after.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(task/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        save(out/'verification.json',{'frozen_assets_changed':changes,'integrity_before_after_passed':True})
        proc['exit_code']=0
    except BaseException:
        proc['exit_code']=1
        raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(out/'process.json',proc)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    ap=argparse.ArgumentParser()
    for name in ['task-root','input','cache-run','prior-analysis','trackeval','output']:
        ap.add_argument('--'+name,type=pathlib.Path,required=True)
    main(ap.parse_args())
