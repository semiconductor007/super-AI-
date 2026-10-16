"""Frozen appearance intervention; same A cache, missing-feature exact parity, one dev run."""
import argparse,datetime,hashlib,json,os,pathlib,subprocess,sys,time
from types import SimpleNamespace
import av,cv2,numpy as np
import standard_metrics as m

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_reid_v1.solution import Solution
    from participant.bb_reid_v1.embedder import Embedder
    from participant.bb_reid_v1.appearance import association_cost,update_feature
    from core.types import VideoMeta
    from validate import validate_predictions
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    calibration=manifest['name']=='basketball-train-calibration-tracking'
    assert (manifest['name']=='basketball-internal-dev' and len(manifest['videos'])==9) or (calibration and len(manifest['videos'])==12)
    frames=sum(v['n_frames'] for v in manifest['videos']); assert frames==(9000 if calibration else 6750)
    export=json.loads(a.model.with_name('export_report.json').read_text(encoding='utf-8')); assert sha(a.model)==export['onnx_sha256']
    assert not export['dev_or_holdout_accessed']
    retrieval=json.loads((a.retrieval/'retrieval_report.json').read_text(encoding='utf-8')); assert retrieval['model_sha256']==sha(a.model)
    cache=m.rows(a.cache); cache_source=getattr(a,'cache_source',None)
    if cache_source is None:
        assert not calibration and sha(a.cache)=='5c9c28e6582f365de8ce7f1f96ad571a43c6d4aa83766762d390d0a89b74bdea'
    else:
        assert json.loads((cache_source/'process.json').read_text(encoding='utf-8'))['exit_code']==0
        proof=json.loads((cache_source/'verification.json').read_text(encoding='utf-8')); original=json.loads((cache_source/'protocol.json').read_text(encoding='utf-8'))
        assert proof['frames']==frames and proof['cache_SHA']['detections.jsonl']==sha(a.cache)
        assert proof['cache_SHA']['predictions.jsonl']==sha(a.reference)
        for p in [a.input/'manifest.json',a.input/'gt.jsonl']:
            assert original['hashes'][str(p.resolve())]==sha(p)
    assert len(cache)==frames
    fixed=json.loads(a.protocol.read_text(encoding='utf-8')); source=pathlib.Path(__file__).parent
    files=[*a.task_root.glob('participant/bb_reid_v1/*'),source/'run_reid.py',source/'standard_metrics.py',a.protocol,a.cache,a.model,
        a.model.with_name('export_report.json'),a.retrieval/'retrieval_report.json',a.reference,a.input/'manifest.json',a.input/'gt.jsonl']
    if cache_source is not None: files.extend([cache_source/'process.json',cache_source/'verification.json',cache_source/'protocol.json'])
    hashes={str(p.resolve()):sha(p) for p in files if p.is_file()}
    protocol={'started_at':datetime.datetime.now().astimezone().isoformat(),'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.task_root,text=True).strip(),
        'fixed':fixed,'hashes':hashes,'model_sha256':sha(a.model),'model_training_runs':export['our_training_runs'],
        'input_scope':'train-side calibration, not independent validation' if calibration else 'development regression',
        'model_source':export['source_training_dataset'],'timing':'Actual decode/ReID+cached detection tracking, excludes detector, NOT full inference speed'}
    save(a.output/'protocol.json',protocol); proc={'pid':os.getpid(),'started_at':protocol['started_at'],'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        with (a.output/'integrity_before.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        box=np.asarray([0,0,20,40],float); t=SimpleNamespace(tlbr=box,smooth_feat=np.asarray([1.,0.],np.float32))
        d=SimpleNamespace(tlbr=box,curr_feat=np.asarray([1.,0.],np.float32)); far=SimpleNamespace(tlbr=box+100,curr_feat=d.curr_feat)
        assert association_cost([t],[d],np.asarray([[.7]]))[0,0]==0
        assert association_cost([t],[far],np.asarray([[.7]]))[0,0]==.7
        assert association_cost([t],[SimpleNamespace(tlbr=box,curr_feat=-d.curr_feat)],np.asarray([[.7]]))[0,0]==.7
        update_feature(t,SimpleNamespace(curr_feat=np.asarray([0.,1.],np.float32))); assert np.isclose(np.linalg.norm(t.smooth_feat),1)
        class Det:
            def detect(self,image): return self.dets.copy()
        class NullAppearance:
            def extract(self,image,detections): return np.zeros((len(detections),512),np.float32)
        sol=Solution(); sol.config=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8')); sol.det=Det(); sol.embedder=NullAppearance()
        metas={v['video_id']:VideoMeta.from_entry(v) for v in manifest['videos']}; null_path=a.output/'A_without_appearance_predictions.jsonl'
        with null_path.open('x',encoding='utf-8') as output:
            current=None
            for r in cache:
                if current!=r['video_id']:
                    current=r['video_id']; sol.reset(metas[current]); dummy=np.zeros((r['height'],r['width'],3),np.uint8)
                sol.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5)
                for track in sol.process_frame(dummy,{'frame_id':r['frame_id']}): output.write(json.dumps({'video_id':current,**track.to_dict()},ensure_ascii=False)+'\n')
        assert null_path.read_bytes()==a.reference.read_bytes(),'ReID copy without features changed A'
        print('PASS: absent-feature',frames,'frame A byte parity and appearance known answers',flush=True)
        sol.embedder=Embedder(a.model,threads=4); sol.embedder.session.run(None,{'images':np.zeros((1,3,256,128),np.float32)})
        index=0; checks=[]; process_sec=0; path=a.output/'R_ReID_predictions.jsonl'
        with path.open('x',encoding='utf-8') as output:
            for v in manifest['videos']:
                vid=v['video_id']; sol.reset(metas[vid]); count=0; timer=time.perf_counter()
                with av.open(str((a.input/v['path']).resolve())) as video:
                    for f,frame in enumerate(video.decode(video=0)):
                        r=cache[index]; assert r['video_id']==vid and r['frame_id']==f
                        sol.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5); image=frame.to_ndarray(format='rgb24'); t=time.perf_counter()
                        tracks=sol.process_frame(image,{'frame_id':f}); process_sec+=time.perf_counter()-t
                        for track in tracks: output.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
                        count+=1; index+=1
                assert count==v['n_frames']; checks.append({'video_id':vid,'frames':count,'decode_ReID_cached_tracking_sec':time.perf_counter()-timer})
                print('ReID',len(checks),'/',len(manifest['videos']),vid,round(checks[-1]['decode_ReID_cached_tracking_sec'],1),'sec',flush=True)
        assert index==frames; valid=validate_predictions(path,list(metas.values())); assert valid['n_errors']==valid['n_warnings']==0
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); ident=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False}); m.check_adapter(clear,ident)
        truth=m.group(m.rows(a.input/'gt.jsonl')); variants={}
        for name,p in [('A',a.reference),('R_ReID',path)]:
            pred=m.group(m.rows(p)); cr={}; ir={}; videos={}
            for v in manifest['videos']:
                vid=v['video_id']; data=m.data_for(truth[vid],pred[vid],v['n_frames']); cr[vid]=clear.eval_sequence(data); ir[vid]=ident.eval_sequence(data)
                videos[vid]={'game':v['game'],'CLEAR':cr[vid],'Identity':ir[vid],'empty_GT_predictions':sum(len(pred[vid][f]) for f in range(v['n_frames']) if not truth[vid][f])}
            def aggregate(ids): return {'CLEAR':clear.combine_sequences({v:cr[v] for v in ids}),'Identity':ident.combine_sequences({v:ir[v] for v in ids}),
                'empty_GT_predictions':sum(videos[v]['empty_GT_predictions'] for v in ids)}
            variants[name]={'combined':aggregate(list(metas)),'videos':videos,'games':{g:aggregate([v['video_id'] for v in manifest['videos'] if v['game']==g]) for g in sorted({v['game'] for v in manifest['videos']})}}
        old=json.loads((a.prior/'metrics.json').read_text(encoding='utf-8')) if cache_source is not None else json.loads((a.prior/'comparison.json').read_text(encoding='utf-8'))['variants']['A_recovery']['combined']
        assert all(variants['A']['combined'][k]==old[k] for k in ['CLEAR','Identity'])
        save(a.output/'comparison.json',{'scope':'Standard TrackEval, '+('training-side calibration' if calibration else 'development regression')+', not official score','variants':variants})
        assert all(sha(pathlib.Path(p))==h for p,h in hashes.items())
        with (a.output/'integrity_after.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        save(a.output/'verification.json',{'no_feature_A_byte_parity':True,'appearance_known_answers':True,'schema':valid,'video_checks':checks,
            'process_sec_EXCLUDES_detector':process_sec,'ReID_provider':sol.embedder.session.get_providers(),
            'our_training':export['our_training_runs'],'holdout_used':False,'frozen_assets_changed':[]})
        print(json.dumps(m.plain({k:r['combined'] for k,r in variants.items()}),ensure_ascii=False,indent=2),flush=True); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','input','cache','reference','prior','model','retrieval','protocol','trackeval','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    ap.add_argument('--cache-source',type=pathlib.Path)
    main(ap.parse_args())
