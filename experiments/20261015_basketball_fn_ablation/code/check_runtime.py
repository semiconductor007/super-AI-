"""Known-answer checks for lineage, birth-only threshold and preserved tracker state."""
import argparse, json, pathlib, sys
import numpy as np

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--task-root',required=True,type=pathlib.Path)
    a=ap.parse_args(); sys.path.insert(0,str(a.task_root.resolve()))
    from core.types import VideoMeta
    from participant.bb_tracker_ablation_v1.solution import ReferenceSolution,RawBoxSolution,LowerBirthSolution
    cfg=json.loads((a.task_root/'participant/configs/bb_tracker_ablation_v1.json').read_text(encoding='utf-8'))
    meta=VideoMeta.from_entry({'video_id':'toy','path':'unused.mp4','width':200,'height':120,'fps':25,'n_frames':8,'game':'toy','cam':'main'})
    image=np.zeros((120,200,3),np.uint8)
    class Detector:
        def detect(self,frame): return self.dets.copy()
    def run(cls,sequence):
        s=cls(); s.config=cfg; s.det=Detector(); s.reset(meta); outputs=[]
        for f,dets in enumerate(sequence):
            s.det.dets=np.asarray(dets,dtype=np.float32).reshape(-1,5)
            out=s.process_frame(image,{'frame_id':f})
            outputs.append([(x.track_id,x.bbox) for x in out])
            for row in s.last_debug['outputs']:
                assert row['raw_bbox']==s.det.dets[row['detection_index'],:4].tolist()
        return outputs
    sequence=[[[10+f,20,30+f,70,.95]] if f not in (3,4) else [] for f in range(8)]
    ref=run(ReferenceSolution,sequence); raw=run(RawBoxSolution,sequence)
    assert [[x[0] for x in f] for f in ref]==[[x[0] for x in f] for f in raw]
    assert ref[0][0][0]==ref[7][0][0]
    assert raw[7][0][1]==(17.,20.,37.,70.)
    birth=[[[10,20,30,70,.65]],[[11,20,31,70,.65]]]
    assert run(ReferenceSolution,birth)==[[],[]]
    lower=run(LowerBirthSolution,birth)
    assert len(lower[0])==len(lower[1])==1
    # Birth after first frame still requires another high-score match.
    delayed=[[],birth[0],birth[1]]
    lower=run(LowerBirthSolution,delayed)
    assert not lower[0] and not lower[1] and len(lower[2])==1
    print('Known answers passed: exact raw lineage, occlusion ID, birth .65, unchanged delayed confirmation.')

if __name__=='__main__': main()
