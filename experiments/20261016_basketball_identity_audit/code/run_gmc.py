"""One pre-fixed GMC experiment, exact no-GMC parity and standard dev diagnosis."""
import argparse, datetime, hashlib, importlib.util, json, os, pathlib, subprocess, sys, time
from types import SimpleNamespace
import av, cv2, numpy as np
import standard_metrics as m

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); cv2.setRNGSeed(20261016); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_gmc_v1.solution import Solution
    from participant.bb_gmc_v1.gmc import CameraMotion,warp_tracks
    from core.types import VideoMeta
    from validate import validate_predictions
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); assert manifest['name']=='basketball-internal-dev'
    files=[*pathlib.Path(__file__).parent.glob('*.py'),*a.task_root.glob('participant/bb_gmc_v1/*'),a.cache,a.reference,a.input/'manifest.json',a.input/'gt.jsonl',a.task_root/'participant/configs/bb_low_recovery_v1.json']
    hashes={str(p.resolve()):sha(p) for p in files if p.is_file()}
    assert sha(a.cache)=='5c9c28e6582f365de8ce7f1f96ad571a43c6d4aa83766762d390d0a89b74bdea'
    protocol={'started_at':datetime.datetime.now().astimezone().isoformat(),'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.task_root,text=True).strip(),
        'hashes':hashes,'intervention':'GMC only; original detector+A rules+XYAH; no scene gate, no ReID, no training; one dev regression, no sweep',
        'fixed_GMC':{'downscale':4,'max_corners':500,'quality':.01,'min_distance':7,'minimum_points':12,'ransac_px':2,'inlier_fraction':.5,'scale':[.8,1.25],'rotation_max_deg':8,'translation_max_fraction':.15},
        'holdout_accessed':False,'timing':'RGB decode + GMC + cached tracking only, NOT full detector FPS'}
    save(a.output/'protocol.json',protocol); proc={'pid':os.getpid(),'started_at':protocol['started_at'],'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        with (a.output/'integrity_before.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        # Known-answer state and visual translation tests, independent of dev GT.
        track=SimpleNamespace(mean=np.asarray([10,20,.5,40,1,2,.1,3],float),covariance=np.eye(8))
        H=np.asarray([[2,0,7],[0,2,-3]],float); warp_tracks([track],H)
        assert np.allclose(track.mean,[27,37,.5,80,2,4,.1,6]) and np.allclose(np.diag(track.covariance),[4,4,1,4,4,4,1,4])
        rng=np.random.default_rng(20261016); texture=rng.integers(0,256,(480,640,3),dtype=np.uint8)
        moved=cv2.warpAffine(texture,np.asarray([[1,0,8],[0,1,4]],float),(640,480)); cam=CameraMotion()
        assert np.array_equal(cam.update(texture,np.empty((0,5))),np.eye(2,3))
        observed=cam.update(moved,np.empty((0,5))); assert cam.last_info['accepted'] and np.allclose(observed[:,2],[8,4],atol=1),observed
        cache=m.rows(a.cache); assert len(cache)==6750
        class Det:
            def detect(self,image): return self.dets.copy()
        class IdentityMotion:
            last_info={'accepted':False,'reason':'known_identity'}
            def update(self,image,dets): return np.eye(2,3)
        sol=Solution(); sol.config=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8')); sol.det=Det()
        metas={v['video_id']:VideoMeta.from_entry(v) for v in manifest['videos']}
        identity=a.output/'A_identity_motion_predictions.jsonl'
        with identity.open('x',encoding='utf-8') as output:
            current=None
            for r in cache:
                if current!=r['video_id']:
                    current=r['video_id']; sol.reset(metas[current]); sol.gmc=IdentityMotion()
                    dummy=np.zeros((r['height'],r['width'],3),np.uint8)
                sol.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5)
                for track in sol.process_frame(dummy,{'frame_id':r['frame_id']}): output.write(json.dumps({'video_id':current,**track.to_dict()},ensure_ascii=False)+'\n')
        assert identity.read_bytes()==a.reference.read_bytes(),'No-motion tracker copy changed A'
        print('PASS: identity-motion 6750-frame A byte parity; synthetic translation and XYAH/covariance answers',flush=True)
        predictions=a.output/'M_GMC_predictions.jsonl'; transforms=[]; checks=[]; index=0; process_sec=0
        with predictions.open('x',encoding='utf-8') as output:
            for v in manifest['videos']:
                vid=v['video_id']; sol.reset(metas[vid]); cv2.setRNGSeed(20261016); count=0; timer=time.perf_counter()
                with av.open(str((a.input/v['path']).resolve())) as video:
                    for f,frame in enumerate(video.decode(video=0)):
                        r=cache[index]; assert r['video_id']==vid and r['frame_id']==f
                        sol.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5); image=frame.to_ndarray(format='rgb24'); t=time.perf_counter()
                        tracks=sol.process_frame(image,{'frame_id':f}); process_sec+=time.perf_counter()-t
                        for track in tracks: output.write(json.dumps({'video_id':vid,**track.to_dict()},ensure_ascii=False)+'\n')
                        transforms.append({'video_id':vid,'frame_id':f,**sol.gmc.last_info}); count+=1; index+=1
                assert count==v['n_frames']; checks.append({'video_id':vid,'frames':count,'decode_GMC_cached_tracking_sec':time.perf_counter()-timer})
                print('GMC',len(checks),'/9',vid,flush=True)
        assert index==6750
        with (a.output/'camera_motion.jsonl').open('x',encoding='utf-8') as f:
            for r in transforms: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        valid=validate_predictions(predictions,list(metas.values())); assert valid['n_errors']==valid['n_warnings']==0
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); ident=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False}); m.check_adapter(clear,ident)
        gt=m.group(m.rows(a.input/'gt.jsonl')); variants={}
        for name,path in [('A',a.reference),('M_GMC',predictions)]:
            pred=m.group(m.rows(path)); cr={}; ir={}; videos={}
            for v in manifest['videos']:
                vid=v['video_id']; data=m.data_for(gt[vid],pred[vid],v['n_frames']); cr[vid]=clear.eval_sequence(data); ir[vid]=ident.eval_sequence(data)
                videos[vid]={'game':v['game'],'CLEAR':cr[vid],'Identity':ir[vid],'empty_GT_predictions':sum(len(pred[vid][f]) for f in range(v['n_frames']) if not gt[vid][f])}
            def aggregate(vids): return {'CLEAR':clear.combine_sequences({v:cr[v] for v in vids}),'Identity':ident.combine_sequences({v:ir[v] for v in vids}),
                'empty_GT_predictions':sum(videos[v]['empty_GT_predictions'] for v in vids)}
            variants[name]={'combined':aggregate(list(metas)),'videos':videos,'games':{g:aggregate([v['video_id'] for v in manifest['videos'] if v['game']==g]) for g in sorted({v['game'] for v in manifest['videos']})}}
        prior=json.loads((a.prior/'comparison.json').read_text(encoding='utf-8'))['variants']['A_recovery']['combined']
        assert all(variants['A']['combined'][k]==prior[k] for k in ['CLEAR','Identity'])
        save(a.output/'comparison.json',{'metric':'standard TrackEval NOT official score','variants':variants})
        save(a.output/'verification.json',{'identity_motion_A_byte_parity':True,'synthetic_translation':observed.tolist(),'XYAH_covariance_known_answers':True,'schema':valid,'videos':checks,
            'camera_transforms_accepted':sum(r['accepted'] for r in transforms),'frames':len(transforms),'process_sec_EXCLUDES_detector':process_sec,
            'frozen_assets_changed':[p for p,h in hashes.items() if sha(pathlib.Path(p))!=h],'holdout_used':False,'detector_training':0,'classifier_training':0})
        assert all(sha(pathlib.Path(p))==h for p,h in hashes.items())
        with (a.output/'integrity_after.txt').open('x',encoding='utf-8') as f:
            assert subprocess.run([sys.executable,str(a.task_root/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT).returncode==0
        print(json.dumps(m.plain({k:v['combined'] for k,v in variants.items()}),ensure_ascii=False,indent=2),flush=True); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','input','cache','reference','trackeval','prior','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
