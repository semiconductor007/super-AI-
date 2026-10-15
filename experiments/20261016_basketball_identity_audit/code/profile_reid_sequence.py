"""Independent 30-real-frame profile; leave frozen full regression untouched."""
import argparse,cProfile,io,json,pathlib,pstats,sys,time
import av,cv2,numpy as np

def main(a):
    cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_reid_v1.solution import Solution
    from participant.bb_reid_v1.embedder import Embedder
    from core.types import VideoMeta
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); v=manifest['videos'][0]
    cache=[]
    with a.cache.open(encoding='utf-8') as f:
        for _ in range(a.start+30): cache.append(json.loads(f.readline()))
    sol=Solution(); sol.config=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8')); sol.embedder=Embedder(a.model,threads=4)
    class D:
        def detect(self,image): return self.dets.copy()
    sol.det=D(); sol.reset(VideoMeta.from_entry(v)); times=[]
    profile=cProfile.Profile(); profile.enable()
    with av.open(str((a.input/v['path']).resolve())) as video:
        for f,frame in enumerate(video.decode(video=0)):
            if f<a.start: continue
            r=cache[f]; sol.det.dets=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5); image=frame.to_ndarray(format='rgb24')
            t=time.perf_counter(); sol.process_frame(image,{'frame_id':f}); times.append(time.perf_counter()-t)
            if f==a.start+29: break
    profile.disable(); s=io.StringIO(); pstats.Stats(profile,stream=s).sort_stats('tottime').print_stats(25)
    a.output.with_suffix('.txt').write_text(s.getvalue(),encoding='utf-8'); a.output.write_text(json.dumps({'process_times':times,'median':float(np.median(times))},indent=2),encoding='utf-8')
    print(s.getvalue(),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','input','cache','model','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    ap.add_argument('--start',type=int,default=0)
    main(ap.parse_args())
