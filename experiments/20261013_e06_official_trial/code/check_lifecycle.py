"""Exercise inherited prefill, no-detection, long-video and reset behavior."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import types


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];task=exp/'versions/v001/participant/pingpang'
    sys.path.insert(0,str(task));stub=types.ModuleType('participant.ball_detector');stub.BallDetector=None
    sys.modules['participant.ball_detector']=stub
    from participant.solution import Solution as B0
    from participant.e06_v001.solution import Solution as E06
    from core.types import VideoMeta
    class Frame:
        def copy(self):return self
    class Detector:
        def __init__(self,empty=False):self.empty=empty
        def reset(self):self.calls=0
        def detect(self,img,w,h):
            f=self.calls;self.calls+=1
            # f0 is intentionally nonempty, unlike historical public replay.
            return None if self.empty else dict(x=900.,y=500.+[0,10,20,10,0][f%5],conf=.95)
    class Locator:
        def __init__(self):self.calls=0
        def locate(self,frames):
            assert len(frames)==3;self.calls+=1
            return None,dict(observations=[dict(box=[600,400,1300,700],score=.9) for _ in range(3)])
    checks=[]
    def check(name,test):
        assert test,name;checks.append(dict(name=name,passed=True))
    def run(s,n=50,vid='synthetic'):
        meta=VideoMeta(vid,'synthetic.mp4','0度',25,1920,1080,n)
        s.reset(meta);preds=[]
        for f in range(n):preds.extend(p.to_dict() for p in s.process_frame(Frame(),dict(frame_id=f,width=1920,height=1080)))
        preds.extend(p.to_dict() for p in s.finish_video(meta));return meta,preds
    base=B0();base.det=Detector();meta,b=run(base)
    check('nonempty initial detector prefill exercised',len(b)>0 and base.traj[0][0]==0)
    for enabled in (False,True):
        s=E06();s.config=replace(s.config,enabled=enabled);s.det=Detector();s.locator=Locator()
        meta,c=run(s)
        check(f'prefill exact enabled={enabled}',c==b)
        check(f'one detector call per processing frame enabled={enabled}',s.det.calls==meta.n_frames)
        check(f'finish idempotent enabled={enabled}',s.finish_video(meta)==[])
        check(f'table locator call count enabled={enabled}',s.locator.calls==int(enabled))
        _,c2=run(s,vid='synthetic_reset')
        check(f'reset isolates next video enabled={enabled}',c2==c)
    s=E06();s.det=Detector();s.locator=Locator();meta,p=run(s,n=251)
    base=B0();base.det=Detector();_,b=run(base,n=251)
    check('long video exact fallback',p==b and s.locator.calls==0 and not s.table_frames)
    check('long video diagnostic explicit',s.event_diagnostics['prior']['reason']=='long_video_outside_v001_scope')
    s=E06();s.det=Detector(empty=True);s.locator=Locator();_,p=run(s)
    check('empty detector emits nothing',p==[])
    s=E06();s.det=Detector();s.locator=Locator();meta=VideoMeta('bad','x','0度',25,1920,1080,50);s.reset(meta)
    try:s.process_frame(Frame(),dict(frame_id=1,width=1920,height=1080))
    except ValueError:check('noncontiguous frame rejected',True)
    else:raise AssertionError('Noncontiguous frame accepted')
    try:s.finish_video(meta)
    except ValueError:check('incomplete finish rejected',True)
    else:raise AssertionError('Incomplete finish accepted')
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'checks.json').write_text(json.dumps(dict(status='ok',checks=checks,n_checks=len(checks),
        detector_inference=False,prepare_tested=False),indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(passed=len(checks))))


if __name__=='__main__':main()
