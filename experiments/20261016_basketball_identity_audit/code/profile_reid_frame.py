"""Inspect real frame costs separately from the frozen run; no accuracy tuning."""
import argparse,json,pathlib,sys,time
import av,cv2,numpy as np

def main(a):
    cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_reid_v1.solution import Solution
    from participant.bb_reid_v1.embedder import Embedder
    from core.types import VideoMeta
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); v=manifest['videos'][0]
    cache=json.loads(a.cache.open(encoding='utf-8').readline()); dets=np.asarray(cache['detections'],dtype=cache['dtype'])
    with av.open(str((a.input/v['path']).resolve())) as video: image=next(video.decode(video=0)).to_ndarray(format='rgb24')
    embedder=Embedder(a.model,threads=4); values=[]
    for _ in range(3):
        t=time.perf_counter(); features=embedder.extract(image,dets); values.append(time.perf_counter()-t)
    from threadpoolctl import threadpool_info,threadpool_limits
    timings=[]
    class D:
        def detect(self,image): return dets.copy()
    class E:
        def extract(self,image,detections): return features.copy()
    for limit in [None,1]:
        manager=threadpool_limits(limits=limit)
        with manager:
            sol=Solution(); sol.config=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8')); sol.det=D(); sol.embedder=E(); sol.reset(VideoMeta.from_entry(v))
            t=time.perf_counter()
            for f in range(30): sol.process_frame(image,{'frame_id':f})
            timings.append({'BLAS_threads_limit':limit,'cached_embedding_tracker30frames_sec':time.perf_counter()-t})
    result={'detections':len(dets),'actual_crop_OSNet_times':values,'cached_embed_tracker':timings,'threadpools':threadpool_info(),
        'synthetic_speed_diagnostic_NOT_full_FPS':True,'frozen_run_not_modified':True}
    a.output.write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','input','cache','model','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
