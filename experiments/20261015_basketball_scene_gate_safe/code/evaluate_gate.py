"""One G3 dev regression after train-only policy freeze; replay A and G1 exactly."""
import argparse, datetime, hashlib, importlib.util, json, os, pathlib, subprocess, sys, time
import av, cv2, numpy as np
import standard_metrics as diag

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(diag.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    cv2.setNumThreads(1)
    a.output.mkdir(parents=True,exist_ok=False); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_scene_confirm_v1.solution import Solution
    from participant.bb_scene_confirm_v1.linear import Linear
    from participant.bb_scene_gate_v1.forest import Forest,GateState
    from core.types import VideoMeta
    from validate import validate_predictions
    source=pathlib.Path(__file__).resolve().parent
    train=json.loads((a.trained/'training_report.json').read_text(encoding='utf-8'))
    assert not train['dev_used_for_fit_or_threshold'] and not train['holdout_accessed']
    policy=json.loads((a.policy_dir/'structural_policy.json').read_text(encoding='utf-8'))
    calibration=json.loads((a.policy_dir/'training_report.json').read_text(encoding='utf-8'))
    assert not policy['dev_used_for_selection'] and not policy['holdout_accessed']
    assert sha(a.policy_dir/'structural_policy.json')==calibration['new_policy_sha256']
    structural_model=a.policy_dir/'scene_confirm_v1.npz'
    assert sha(structural_model)==policy['model_sha256']==calibration['model_sha256']
    model=a.trained/'scene_gate_v1.npz'; assert sha(model)==train['model_sha256']
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev' and len(manifest['videos'])==9
    cache=a.cache_run/'detections.jsonl'; assert sha(cache)=='5c9c28e6582f365de8ce7f1f96ad571a43c6d4aa83766762d390d0a89b74bdea'
    base=a.baseline_run/'A_recovery/predictions.jsonl'
    assert json.loads((a.baseline_run/'process.json').read_text(encoding='utf-8'))['exit_code']==0
    files=[*source.glob('*.py'),*a.task_root.glob('participant/bb_scene_gate_v1/*'),*a.task_root.glob('participant/bb_scene_confirm_v1/*'),
        structural_model,a.policy_dir/'structural_policy.json',a.policy_dir/'training_report.json',
        a.input/'manifest.json',a.input/'gt.jsonl',cache,base,model,a.trained/'training_report.json',
        a.task_root/'participant/configs/bb_low_recovery_v1.json']
    hashes={str(p.resolve()):sha(p) for p in files if p.is_file()}
    protocol={'frozen_at':datetime.datetime.now().astimezone().isoformat(),
        'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.task_root,text=True).strip(),
        'hashes':hashes,'threshold':policy['threshold'],'close_after':3,
        'scope':'G3 RF and structure consensus, train-only grouped crossfit zero-closure threshold; one dev regression, NOT independent evaluation; holdout untouched',
        'timing':'Actual RGB decode and gate + cached tracker; excludes detector, NOT full inference FPS'}
    save(a.output/'protocol.json',protocol)
    process={'pid':os.getpid(),'started_at':protocol['frozen_at'],'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',process)
    try:
        with (a.output/'integrity_before.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        state=GateState(.5,3); assert [state.update(x) for x in [.1,.1,.1,.9]]==[True,True,False,True]
        records=diag.rows(cache); assert len(records)==6750
        metas={v['video_id']:VideoMeta.from_entry(v) for v in manifest['videos']}
        class Detector:
            def detect(self,image): return self.dets.copy()
        sol=Solution(); sol.config=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8'))
        sol.gate_model=Forest(model); sol.confirm_model=Linear(structural_model); sol.det=Detector(); index=0; gate_sec=0; video_checks=[]
        before=a.output/'A_replay_predictions.jsonl'; after=a.output/'G3_gate_predictions.jsonl'; decisions=[]
        replay_g1=a.output/'G1_replay_predictions.jsonl'
        with before.open('x',encoding='utf-8') as b,after.open('x',encoding='utf-8') as g,replay_g1.open('x',encoding='utf-8') as h:
            for v in manifest['videos']:
                vid=v['video_id']; sol.reset(metas[vid]); old_state=GateState(train['threshold'],3); count=0; start=time.perf_counter()
                with av.open(str((a.input/v['path']).resolve())) as video:
                    for f,frame in enumerate(video.decode(video=0)):
                        r=records[index]; assert r['video_id']==vid and r['frame_id']==f
                        sol.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5)
                        image=frame.to_ndarray(format='rgb24'); timer=time.perf_counter()
                        tracks=sol.process_frame(image,{'frame_id':f}); gate_sec+=time.perf_counter()-timer
                        old_emit=old_state.update(sol.last_gate['prob_live'])
                        assert not old_emit or sol.last_gate['emit'],'G3 may only relax G1 closures'
                        for track in sol.last_pre_gate_tracks:
                            b.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
                        for track in tracks: g.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
                        if old_emit:
                            for track in sol.last_pre_gate_tracks: h.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
                        decisions.append({'video_id':vid,'frame_id':f,'G1_emit':old_emit,**sol.last_gate})
                        count+=1; index+=1
                assert count==v['n_frames']
                video_checks.append({'video_id':vid,'frames':count,'decode_gate_cached_A_sec':time.perf_counter()-start})
                print('gate',len(video_checks),'/9',vid,'frames',count,flush=True)
        assert index==6750 and before.read_bytes()==base.read_bytes(),'A changed under output gate'
        assert replay_g1.read_bytes()==(a.g1_run/'G_gate_predictions.jsonl').read_bytes(),'G1 replay changed'
        with (a.output/'gate_decisions.jsonl').open('x',encoding='utf-8') as f:
            for r in decisions: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        validation={n:validate_predictions(p,list(metas.values())) for n,p in [('A',before),('G1',replay_g1),('G3',after)]}
        assert all(x['n_errors']==x['n_warnings']==0 for x in validation.values())
        CLEAR,Identity=diag.setup(a.trackeval)
        assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.trackeval,text=True).strip()=='12c8791b303e0a0b50f753af204249e622d0281a'
        clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False}); diag.check_adapter(clear,identity)
        old_code=a.task_root.parents[1]/'experiments/20261015_basketball_fn_ablation/code/evaluate.py'
        spec=importlib.util.spec_from_file_location('old_clear_masks',old_code); old=importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
        gt=diag.group(diag.rows(a.input/'gt.jsonl')); result={'protocol':'Standard TrackEval, NOT official score','variants':{}}
        masks={}; errors=[]
        for name,path in [('A',before),('G1',replay_g1),('G3',after)]:
            pred=diag.group(diag.rows(path)); cr={}; ir={}; pervideo={}; masks[name]={}
            for v in manifest['videos']:
                vid=v['video_id']; data=diag.data_for(gt[vid],pred[vid],v['n_frames'])
                cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
                masks[name][vid],observed=old.clear_matches(gt[vid],pred[vid],v['n_frames'])
                for key in ['CLR_TP','CLR_FN','CLR_FP','IDSW']: assert observed[key]==cr[vid][key]
                blank=[f for f in range(v['n_frames']) if not gt[vid][f]]
                pervideo[vid]={'game':v['game'],'cam':v['cam'],'CLEAR':cr[vid],'Identity':ir[vid],
                    'empty_GT_predictions':sum(len(pred[vid][f]) for f in blank)}
            def agg(vids):
                c=clear.combine_sequences({v:cr[v] for v in vids}); i=identity.combine_sequences({v:ir[v] for v in vids})
                empty=sum(pervideo[v]['empty_GT_predictions'] for v in vids)
                return {'CLEAR':c,'Identity':i,'empty_GT_predictions':empty,
                    'conditional_MOTA_empty_FP_only_NOT_official':1-(c['CLR_FN']+c['IDSW']+empty)/(c['CLR_TP']+c['CLR_FN'])}
            result['variants'][name]={'combined':agg(list(metas)),'videos':pervideo,
                'games':{g:agg([v['video_id'] for v in manifest['videos'] if v['game']==g]) for g in sorted({v['game'] for v in manifest['videos']})}}
        previous=json.loads((a.baseline_run/'comparison.json').read_text(encoding='utf-8'))
        for kind in ['CLEAR','Identity']: assert result['variants']['A']['combined'][kind]==previous['variants']['A_recovery']['combined'][kind]
        old_result=json.loads((a.g1_run/'comparison.json').read_text(encoding='utf-8'))
        assert result['variants']['G1']['combined']==old_result['variants']['G']['combined']
        closed_positive=[]; closed_empty=[]; lost=[]; gained=[]
        for r in decisions:
            if not r['emit']:
                rows=gt[r['video_id']][r['frame_id']]
                record={**r,'GT_boxes':len(rows)}
                (closed_positive if rows else closed_empty).append(record)
        for vid in metas:
            lost.extend({'video_id':vid,'frame_id':f,'gt_track_id':tid} for f,tid in sorted(set(masks['A'][vid])-set(masks['G3'][vid])))
            gained.extend({'video_id':vid,'frame_id':f,'gt_track_id':tid} for f,tid in sorted(set(masks['G3'][vid])-set(masks['A'][vid])))
        gate_report={'closed_positive_frames':len(closed_positive),'closed_empty_frames':len(closed_empty),
            'GT_boxes_on_closed_positive_frames':sum(r['GT_boxes'] for r in closed_positive),
            'predictions_removed_from_empty_GT':sum(r['pre_gate_tracks'] for r in closed_empty),
            'predictions_removed_from_positive_GT':sum(r['pre_gate_tracks'] for r in closed_positive),
            'A_hit_G_missed':len(lost),'A_missed_G_hit':len(gained),
            'closed_positive_examples':closed_positive[:6],'closed_empty_examples':closed_empty[:6],
            'lost_examples':lost[:6],'reference_A_byte_identical':True,'schema':validation,
            'video_checks':video_checks,'RGB_decode_and_cached_A_gate_sec':sum(v['decode_gate_cached_A_sec'] for v in video_checks),
            'cached_A_plus_gate_process_sec_NOT_detector_speed':gate_sec,'reference_G1_byte_identical':True,'G3_relaxes_G1_only':True,
            'final_structural_classifier_new_fits':1,'temporary_structural_classifier_fits':6,'temporary_RF_classifier_fits':6,'detector_fit_runs':0,'holdout_used':False}
        save(a.output/'comparison.json',result); save(a.output/'gate_report.json',gate_report)
        with (a.output/'closed_positive_frames.jsonl').open('x',encoding='utf-8') as f:
            for r in closed_positive: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        changes=[f for f,h in hashes.items() if sha(pathlib.Path(f))!=h]; assert not changes
        with (a.output/'integrity_after.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        save(a.output/'verification.json',{'frozen_assets_changed':changes,'integrity_before_after':True,'reference_A_byte_identical':True,'reference_G1_byte_identical':True})
        print(json.dumps(diag.plain({n:r['combined'] for n,r in result['variants'].items()}),ensure_ascii=False,indent=2),flush=True)
        print(json.dumps(gate_report,ensure_ascii=False,indent=2),flush=True); process['exit_code']=0
    except BaseException:
        process['exit_code']=1; raise
    finally:
        process['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',process)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); ap=argparse.ArgumentParser()
    for n in ['task-root','input','cache-run','baseline-run','trained','trackeval','output','policy-dir','g1-run']:
        ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
