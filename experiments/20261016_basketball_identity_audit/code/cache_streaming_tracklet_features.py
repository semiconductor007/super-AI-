"""Apply the deployable bounded-crop sampler to saved training-side predictions."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys, time
import av, cv2, numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    state={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',state); started=time.perf_counter()
    try:
        manifest=read(a.input/'manifest.json')
        assert manifest['name']=='basketball-train-calibration-tracking' and len(manifest['videos'])==12
        from core.types import Track
        from participant.bb_reid_v1.embedder import Embedder
        from participant.bb_tracklet_link_v1.sampling import TrackletBank,SparseCrops,selected_indices
        # Check retained streaming observations against the direct definition, including long tracks.
        sampler=SparseCrops(); image=np.zeros((8,8,3),np.uint8)
        for length in range(1,751):
            sampler.add(image,[0,0,8,8])
            assert [i for i,_ in sampler.samples()]==selected_indices(length)
            assert len(sampler.samples())<=5
        model=Embedder(a.model,threads=4); grouped=collections.defaultdict(lambda:collections.defaultdict(list))
        for line in a.predictions.read_text(encoding='utf-8').splitlines():
            row=json.loads(line); grouped[row['video_id']][row['frame_id']].append(row)
        module=a.task_root/'participant/bb_tracklet_link_v1/sampling.py'
        frozen={str(p):sha(p) for p in [a.predictions,a.model,a.input/'manifest.json',pathlib.Path(__file__),module]}
        save(a.output/'protocol.json',{'hashes':frozen,'dataset':manifest['name'],'GT_opened':False,'holdout_used':False,
            'features_per_tracklet_max':5,'sampling':'endpoint_priority_v1','source':'saved train-cal predictions',
            'runtime_shared_sampler':True,'batch_size':32})
        tracks=[]; features=[]; selections=[]; decoded=0; peak_bytes=0
        for video in manifest['videos']:
            vid=video['video_id']; bank=TrackletBank(vid); count=0
            with av.open(str((a.input/video['path']).resolve())) as source:
                for fid,frame in enumerate(source.decode(video=0)):
                    rows=grouped[vid][fid]
                    if rows:
                        rgb=frame.to_ndarray(format='rgb24')
                        for row in rows: bank.observe(rgb,Track(fid,row['track_id'],tuple(row['bbox'])))
                    count+=1
            assert count==video['n_frames']; decoded+=count
            rows,values,samples=bank.extract(model); offset=len(features); track_offset=len(tracks)
            for row in rows: row['samples']=[i+offset for i in row['samples']]
            for sample in samples: sample.update(video_id=vid,track_index=sample['track_index']+track_offset)
            tracks.extend(rows); features.extend(values); selections.extend(samples); peak_bytes=max(peak_bytes,bank.peak_patch_bytes)
            print('streaming samples',vid,'tracks',len(tracks),'features',len(features),flush=True)
        assert decoded==9000
        np.savez_compressed(a.output/'features.npz',features=np.asarray(features,np.float32).reshape(-1,512))
        save(a.output/'tracklets.json',tracks); save(a.output/'samples.json',selections)
        assert all(sha(pathlib.Path(p))==digest for p,digest in frozen.items())
        save(a.output/'verification.json',{'decoded_frames':decoded,'tracks':len(tracks),'samples':len(features),
            'feature_shape':[len(features),512],'GT_opened':False,'elapsed_sec':time.perf_counter()-started,
            'peak_patch_bytes_at_video_flush':peak_bytes,'streaming_sampling_known_answers_750_lengths':True,
            'files':{p.name:sha(p) for p in [a.output/'features.npz',a.output/'tracklets.json',a.output/'samples.json']}})
        state['exit_code']=0
    except BaseException: state['exit_code']=1; raise
    finally:
        state['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','predictions','model','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
