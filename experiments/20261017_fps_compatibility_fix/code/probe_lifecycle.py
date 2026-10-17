"""CPU lifecycle probe using explicit fake models/detections, never an accuracy test."""
import argparse,hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',required=True);ap.add_argument('--output',required=True);a=ap.parse_args()
    project=Path(a.project);sys.dont_write_bytecode=True;sys.path.insert(0,str(project/'participant/pingpang'))
    import numpy as np
    from run import load_solution
    from core.types import VideoMeta
    from participant.e05_gap_v001.solution import RecordingDetector
    from participant.z_auto_v001.engine import Engine
    class FakeBall:
        def reset(self):self.i=0
        def detect(self,*unused):
            ys=[400,402,407,404,401,399,401,402,400]
            p=dict(x=900.+self.i,y=float(ys[self.i]),conf=.99);self.i+=1;return p
    class FakeTable:
        def infer_reference(self,rgb):return dict(geometry=dict(usable=False,reason='explicit_test_stub'),keypoints_xy=[],visibility=[],raw_peak=[])
    class FakeZ:
        def predict(self,*unused):raise AssertionError('No learned forward permitted in this probe')
    cases=[]
    for fps in (25.,24.999,24.975,25.001,25.025,24.,26.):
        entry=dict(video_id='fps_probe',path='not_opened.mp4',angle='0',fps=fps,width=1920,height=1080,n_frames=9)
        meta=VideoMeta.from_entry(entry);solution=load_solution('participant.solution:Solution')
        solution.det=RecordingDetector(FakeBall());solution.engine=Engine(FakeTable(),FakeZ(),1)
        solution.locator=SimpleNamespace(locate=lambda frames:(None,dict(observations=[])))
        events=[];row=dict(manifest_fps=fps,runner_fps=meta.fps)
        try:
            solution.reset(meta)
            image=np.zeros((1080,1920,3),np.uint8)
            for f in range(9):events.extend(p.to_dict() for p in solution.process_frame(image,dict(frame_id=f,width=1920,height=1080)))
            events.extend(p.to_dict() for p in solution.finish_video(meta))
            row.update(status='ok',events=events,processed=solution.processed)
        except Exception as e:row.update(status='failed',error=repr(e))
        finally:
            if getattr(solution,'pipeline',None) is not None:solution.pipeline.close()
        cases.append(row)
    r=dict(scope='Actual default lifecycle with fake ball/table/z; no learned-model accuracy or FPS claim',
           model_forwards=0,cases=cases,official_core_types_sha256=hashlib.sha256((project/'participant/pingpang/core/types.py').read_bytes()).hexdigest())
    Path(a.output).write_bytes((json.dumps(r,indent=2)+'\n').encode());print(json.dumps(cases))
if __name__=='__main__':main()
