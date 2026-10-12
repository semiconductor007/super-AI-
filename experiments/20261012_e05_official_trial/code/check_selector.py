"""Behavioral checks for baseline preservation, ambiguity and lifecycle boundaries."""
import argparse
from dataclasses import asdict
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import types


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];version=exp/'versions/v001'
    sys.path.insert(0,str(version/'participant/pingpang'))
    from participant.e05_v001.selection import Config,candidates_from_traj,select,relation,support
    cfg=Config(**json.loads((version/'participant/pingpang/participant/e05_v001/config.json').read_text()))
    assert asdict(cfg)==json.loads((exp/'protocol.json').read_text())['config']
    spec=importlib.util.spec_from_file_location('rp',exp.parents[0]/'20261011_e03_official_trial/code/replay.py')
    rp=importlib.util.module_from_spec(spec);spec.loader.exec_module(rp)
    ns=rp.native_emit((version/'participant/pingpang/participant/solution.py').read_text(encoding='utf8'))
    checks=[]
    def base(traj):
        obj=type('State',(),{})();obj.traj=traj;obj.last_emit=-10000
        # These fixtures are complete trajectories; process-time and tail
        # boundary equivalence are exercised separately on real cached streams.
        return [vars(p) for p in ns['_emit'](obj,1)]
    def shape(xmove=True,peaks=(6,10,16)):
        return [(f,100.+(30*f if xmove else 0),100.+sum(3*max(0,2-abs(f-k)) for k in peaks),.95) for f in range(21)]
    def key(p):return p['frame_id'],p['x'],p['y']
    traj=shape();b=base(traj);out,d=select(traj,b,cfg)
    assert len(b)==2 and len(out)==3 and {key(p) for p in b}.issubset({key(p) for p in out})
    checks.append('clean separate nearby turn is released; future baseline also retained')
    traj=shape(False);b=base(traj);out,d=select(traj,b,cfg)
    assert out==b and any(p['evidence']['relation']=='same_or_near' for q in d['decisions'] for p in q.get('pairs',[]))
    checks.append('same spatial location keeps inherited suppression')
    traj=shape();traj[10]=(10,traj[10][1]+500,traj[10][2],.95);b=base(traj);out,d=select(traj,b,cfg)
    assert len(out)==len(b) and support(candidates_from_traj(traj)[1],traj,cfg)['reason']=='isolated_step_outlier'
    checks.append('isolated center jump is unknown, not a certified separate turn')
    traj=[p for p in shape() if p[0] not in (8,9)];b=base(traj);out,d=select(traj,b,cfg)
    assert out==b
    checks.append('three-frame missing span falls back to inherited suppression')
    traj=shape();cs=candidates_from_traj(traj)
    # Fix a future original event at the same location as the proposed middle
    # addition. Comparing only an earlier anchor would release it incorrectly.
    traj[16]=(16,traj[10][1],traj[16][2],.95)
    b=base(traj);out,d=select(traj,b,cfg)
    assert out==b
    checks.append('all future anchors checked; no one-sided conflict release')
    assert select([],[],cfg)[0]==[] and candidates_from_traj([(0,1.,2.,.9)])==[]
    checks.append('empty and single-point trajectories have no event')
    traj=shape();b=base(traj);out,d=select(traj,b,cfg)
    assert all(any(key(p)==key(q) for q in candidates_from_traj(traj)) for p in out)
    checks.append('all outputs keep an observed candidate frame and coordinate')
    a,c=candidates_from_traj(traj)[0],candidates_from_traj(traj)[2]
    assert relation(a,c,traj,cfg)['relation']=='outside_time_radius'
    checks.append('exactly ten frames lies outside the conflict radius')
    traj=shape(peaks=(18,));cs=candidates_from_traj(traj)
    # Last peak with only one right support is an original-tail candidate,
    # but cannot be certified for new release requiring two support points.
    shortened=traj[:-1];tail=candidates_from_traj(shortened)[0]
    assert support(tail,shortened,cfg)['reason']=='insufficient_two_sided_support'
    checks.append('tail ambiguity does not manufacture extra support')
    try:select([(2,1.,2.,.9),(1,1.,2.,.9)],[],cfg)
    except ValueError:pass
    else:raise AssertionError('Unordered trajectory accepted')
    checks.append('invalid processing-frame order rejected')
    try:select(shape(),[dict(frame_id=0,x=1.,y=2.)],cfg)
    except ValueError:pass
    else:raise AssertionError('Unknown baseline event accepted')
    checks.append('baseline must come from the same complete Y-candidate stream')
    # All pairwise anchors, not transitive connected components, are used.
    traj=shape();out,d=select(traj,base(traj),cfg)
    addition=next(q for q in d['decisions'] if q['accepted'])
    assert len(addition['pairs'])==2
    checks.append('candidate is tested against each local anchor rather than chain merging')
    # Exercise the inherited official lifecycle including a nonempty f=0
    # prefill; unlike the historical replay, this verifies it is not discarded.
    stub=types.ModuleType('participant.ball_detector')
    def unusable(*a,**k):raise AssertionError('Real prepare unavailable locally')
    stub.BallDetector=unusable;sys.modules['participant.ball_detector']=stub
    from participant.solution import Solution as Original
    from participant.e05_v001.solution import Solution as Candidate
    from core.types import VideoMeta
    class Detector:
        def reset(self):self.calls=0
        def detect(self,*args):
            p=shape()[self.calls];self.calls+=1
            return dict(x=p[1],y=p[2],conf=p[3])
    baseline=[];candidate=[]
    meta=VideoMeta('synthetic','synthetic.mp4','0度',25,1920,1080,21)
    obj=None
    for cls,out in ((Original,baseline),(Candidate,candidate)):
        obj=cls();obj.det=Detector();obj.reset(meta)
        for f in range(21):out.extend(p.to_dict() for p in obj.process_frame(None,dict(frame_id=f,width=1920,height=1080,pts=None)))
        out.extend(p.to_dict() for p in obj.finish_video(meta))
        assert obj.det.calls==21
    assert {key(p) for p in baseline}.issubset({key(p) for p in candidate})
    assert obj.traj[0][0]==0 and obj.finish_video(meta)==[]
    checks.append('nonempty initial official prefill preserved; no extra detection or repeated flush')
    obj.reset(meta)
    assert obj.baseline==[] and obj.traj==[] and not obj.finished and obj.det.calls==0
    checks.append('reset clears cross-video state and detector stack')
    try:obj.process_frame(None,dict(frame_id=1,width=1920,height=1080,pts=None))
    except ValueError:pass
    else:raise AssertionError('Out-of-order process frame accepted')
    checks.append('runtime rejects skipped processing frame')
    try:obj.finish_video(meta)
    except ValueError:pass
    else:raise AssertionError('Incomplete video accepted')
    checks.append('runtime does not claim a complete video before every frame is processed')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:json.dump(dict(status='ok',count=len(checks),checks=checks,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),prepare_tested=False),f,ensure_ascii=False,indent=2)
    print(json.dumps(dict(status='ok',count=len(checks)),ensure_ascii=False))


if __name__=='__main__':main()
