"""Independent-support geometry and actual R-entry checks, no vision runtime."""
import argparse
import json
from pathlib import Path
import sys
import types


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--code-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    sys.path.insert(0,str(args.code_root/'participant/pingpang'))
    from participant.e03_events import EventConfig,generate_events
    s=EventConfig();r=EventConfig(variant='R');checks=[]
    def path(pos):return [dict(frame_id=f,timestamp_sec=f/25,x=x,y=y,confidence=.9,visible=True) for f,(x,y) in enumerate(pos)]
    line=path([(900+10*f,300+4*f) for f in range(16)])
    spike=[dict(p) for p in line];spike[5]['y']+=100
    assert generate_events(spike,s)[0] and not generate_events(spike,r)[0]
    checks.append('center_spike_and_adjacent_return_spikes_suppressed')
    turn=path([(900+(f-5)*(10 if f<=5 else 4),300+(f-5)*(4 if f<=5 else 10)) for f in range(16)])
    events,d=generate_events(turn,r)
    assert [p['frame_id'] for p in events]==[5] and events[0]['attenuation']>1-1e-12
    checks.append('ideal_turn_retained')
    rotated=[dict(p,x=1200-p['y'],y=p['x']-700) for p in turn]
    assert abs(generate_events(rotated,r)[0][0]['score']-events[0]['score'])<1e-9
    checks.append('extra_support_rotation_invariant')
    short=turn[4:8]
    eo,ed=generate_events(short,r)
    assert [p['frame_id'] for p in eo]==[5] and not eo[0]['extra_support']
    checks.append('insufficient_extra_support_keeps_short_score')
    gap=[p for p in turn if p['frame_id'] not in (1,2,3)]
    _,gd=generate_events(gap,r)
    center=next(p for p in gd['centers'] if p['frame_id']==5)
    assert center['extra_support'] is False and center['score']==center['raw_score']
    checks.append('extra_side_long_gap_is_unknown_not_rejection')
    for rows in (line,spike,turn,rotated,gap):
        for p in generate_events(rows,r)[1]['centers']:
            if p['score'] is not None:assert 0<=p['score']<=p['raw_score']+1e-9
    checks.append('independent_support_never_increases_center_strength')
    curve=path([(900+10*f,100+2*f*f) for f in range(16)])
    assert [p['frame_id'] for p in generate_events(curve,r)[0]]==[1]
    checks.append('known_curvature_boundary_limitation_retained')
    stub=types.ModuleType('participant.ball_detector')
    def unusable(*a,**k):raise AssertionError('No model/prepare in local recorded-detector check')
    stub.BallDetector=unusable;sys.modules['participant.ball_detector']=stub
    from participant.solution_e03_r import Solution
    from core.types import VideoMeta
    class Det:
        def reset(self):self.f=0
        def detect(self,frame,w,h):
            f=self.f;self.f+=1
            if not f:return None
            p=turn[f-1];return dict(x=p['x'],y=p['y'],conf=p['confidence'])
    sol=Solution();sol.det=Det();meta=VideoMeta('r','unused','0度',25,1920,1080,len(turn))
    assert sol.event_config.variant=='R'
    sol.reset(meta)
    for f in range(len(turn)):sol.process_frame(None,dict(frame_id=f,width=1920,height=1080,pts=None))
    assert [p.frame_id for p in sol.finish_video(meta)]==[5] and sol.det.f==len(turn)
    checks.append('actual_R_entry_uses_R_and_preserves_ch1_lag_no_tail')
    result=dict(status='ok',n_checks=len(checks),passed=checks,prepare_tested=False,opencv_import_stub_used=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(result,ensure_ascii=False))


if __name__=='__main__':main()
