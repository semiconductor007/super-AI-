"""Independent correctness checks for the NumPy/SciPy ByteTrack adaptation."""
import argparse, itertools, json, pathlib, sys
import numpy as np


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--task-root',type=pathlib.Path,required=True)
    args=ap.parse_args(); sys.path.insert(0,str(args.task_root))
    from participant.bb_bytetrack_v1.matching import linear_assignment,ious
    from participant.bb_bytetrack_v1.basetrack import BaseTrack
    from participant.bb_bytetrack_v1.byte_tracker import BYTETracker
    from participant.bb_bytetrack_v1.solution import Solution
    from types import SimpleNamespace
    # Exhaustive oracle for optional assignments; tests rectangular/empty cases
    # and avoids an implementation-shaped comparison with another Hungarian call.
    rng=np.random.default_rng(20261015); checked=0
    for n in range(5):
        for m in range(5):
            for trial in range(5):
                cost=rng.random((n,m)); threshold=0.65
                pairs,ua,ub=linear_assignment(cost,threshold)
                actual=sum(cost[r,c] for r,c in pairs)+threshold/2*(len(ua)+len(ub))
                best=float('inf')
                for k in range(min(n,m)+1):
                    for rr in itertools.combinations(range(n),k):
                        for cc in itertools.permutations(range(m),k):
                            v=sum(cost[r,c] for r,c in zip(rr,cc))+threshold/2*(n+m-2*k)
                            best=min(best,v)
                assert abs(actual-best)<1e-10,(cost,actual,best)
                assert len({r for r,c in pairs})==len(pairs)==len({c for r,c in pairs})
                assert all(cost[r,c]<=threshold for r,c in pairs)
                checked+=1
    # Hand-calculated inclusive coordinate overlap: intersection 6*6, area121.
    assert np.isclose(ious([[0,0,10,10]],[[5,5,15,15]])[0,0],36/(121+121-36))
    cfg=SimpleNamespace(track_thresh=.6,match_thresh=.8,track_buffer=36,mot20=False)
    BaseTrack._count=0; tr=BYTETracker(cfg,frame_rate=25); ids=[]
    for f in range(12):
        det=np.empty((0,5),np.float32) if f in (6,7) else np.array([[10+f*3,20,60+f*3,120,.95]],np.float32)
        tracks=tr.update(det,(1080,1920),(1080,1920))
        if tracks: ids.append(tracks[0].track_id)
    assert set(ids)=={1},ids
    # End-to-end adapter checks: isolated per-video ID scope, scale=1 and clip.
    solution=Solution(); solution.config={'track_thresh':.6,'match_thresh':.8,'lost_buffer_frames':30,'mot20':False}
    class Detector:
        def detect(self,frame): return np.array([[-5,-10,50,70,.95]],np.float32)
    solution.det=Detector(); meta=SimpleNamespace(fps=25)
    image=np.zeros((80,100,3),np.uint8)
    for _ in range(2):
        solution.reset(meta); output=solution.process_frame(image,{'frame_id':0})
        assert len(output)==1 and output[0].track_id==1
        assert output[0].bbox==(0.,0.,50.,70.)
        assert solution.tracker.max_time_lost==30
    print(json.dumps({'optional_assignment_cases':checked,'inclusive_iou':'passed','moving_target_and_two_frame_occlusion':'same ID recovered','per_video_id_reset_and_clipping':'passed','buffer_at_25fps':30},indent=2))

if __name__=='__main__': main()
