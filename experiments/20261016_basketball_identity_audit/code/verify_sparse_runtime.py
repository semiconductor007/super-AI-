"""Actual model preparation, repeat-reset determinism, crop equivalence and sampling identity."""
import argparse, datetime, hashlib, json, os, pathlib, sys
import av, cv2, numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    state={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',state)
    try:
        from core.types import VideoMeta,RunContext
        from participant.bb_tracklet_link_v1.solution import Solution
        from participant.bb_tracklet_link_v1.sampling import SparseCrops,selected_indices,encode_patches,crop
        sampler=SparseCrops()
        for index in range(750):
            image=np.full((8,8,3),index%251,np.uint8); sampler.add(image,[0,0,8,8])
            samples=sampler.samples()
            assert [i for i,_ in samples]==selected_indices(index+1)
            assert all(p.shape==(256,128,3) and np.all(p==i%251) for i,p in samples)
        manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); first=manifest['videos'][0]
        video=VideoMeta.from_entry(first); frames=[]
        with av.open(str((a.input/first['path']).resolve())) as source:
            for frame in source.decode(video=0):
                frames.append(frame.to_ndarray(format='rgb24'))
                if len(frames)==40: break
        assert len(frames)==40
        sol=Solution(); context=RunContext(str(a.input),str(a.output),'cpu'); sol.prepare(context)
        assert context.info['backend']=='onnxruntime_cpu'
        boxes=np.asarray([[0,0,100,100,1],[10.1,20.9,80.9,100.1,1],[-50,-50,-20,-20,1]],np.float32)
        direct=sol.embedder.extract(frames[0],boxes)
        sparse=encode_patches(sol.embedder,[crop(frames[0],b) for b in boxes])
        assert np.array_equal(direct,sparse),'Sparse crop preprocessing differs from the trained embedder'
        repeats=[]; checks=[]
        for _ in range(2):
            sol.reset(video)
            for fid,rgb in enumerate(frames): assert sol.process_frame(rgb,{'video_id':video.video_id,'frame_id':fid})==[]
            before=[t.to_dict() for t in sol.buffer]; result=[t.to_dict() for t in sol.finish_video(video)]
            assert len(before)==len(result) and not sol.finish_video(video)
            assert all(a['bbox']==b['bbox'] and a['frame_id']==b['frame_id'] for a,b in zip(before,result))
            assert sol.bank is None and sol.buffer==[]
            repeats.append(result); checks.append(dict(sol.last_link_debug))
        assert repeats[0]==repeats[1]
        module=a.task_root/'participant/bb_tracklet_link_v1'
        save(a.output/'verification.json',{'actual_model_prepare':True,'actual_detector_frames':80,'repeats':checks,
            'repeat_predictions_exact':True,'source_boxes_and_frames_preserved':True,'sampling_indices_and_pixels_750_lengths':True,
            'direct_embedder_vs_sparse_preprocessing_bit_exact':True,'scope':'first40 train-cal frames twice; no GT opened',
            'solution_info':context.info,'GT_opened':False,'holdout_used':False,
            'source_sha256':{str(p):sha(p) for p in module.glob('*.py')}})
        state['exit_code']=0
    except BaseException: state['exit_code']=1; raise
    finally:
        state['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
