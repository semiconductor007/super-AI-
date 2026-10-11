"""Numerical and recorded-detector lifecycle checks, no GPU or real vision.

OpenCV is absent locally. For lifecycle import only, the ball_detector module
is stubbed with an unusable placeholder; prepare and preprocessing are NOT run.
The actual official solution and actual candidate lifecycle methods are loaded.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import types
from dataclasses import replace


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--code-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    sys.path.insert(0,str(args.code_root/'participant/pingpang'))
    from participant.e03_events import EventConfig, generate_events
    cfg=EventConfig()
    passed=[]
    def run(rows):return generate_events(rows,cfg)
    def path(positions):
        return [dict(frame_id=f,timestamp_sec=f/25,visible=True,x=x,y=y,confidence=.9)
                for f,(x,y) in enumerate(positions)]
    def turn(n=16,contact=5.0):
        before=(10,4);after=(4,10)
        return path([(900+(f-contact)*(before if f<=contact else after)[0],
                      300+(f-contact)*(before if f<=contact else after)[1]) for f in range(n)])
    line=path([(900+10*f,300+4*f) for f in range(16)])
    assert run(line)[0]==[];passed.append('constant_velocity_no_event')
    rows=turn();out,diag=run(rows)
    assert [p['frame_id'] for p in out]==[5]
    assert out[0]['x']==900 and out[0]['y']==300
    passed.append('both_axes_monotone_turn_raw_coordinate')
    rotated=[dict(p,x=1200-p['y'],y=p['x']-700) for p in rows]
    ro,_=run(rotated)
    assert [p['frame_id'] for p in ro]==[5] and abs(ro[0]['score']-out[0]['score'])<1e-8
    passed.append('rotation_invariant_vector_score')
    out_half,_=run(turn(contact=5.5))
    assert [p['frame_id'] for p in out_half]==[5]
    passed.append('between_frame_equal_peak_uses_earlier_frame')
    dropped=[p for p in rows if p['frame_id']!=4]
    assert [p['frame_id'] for p in run(dropped)[0]]==[5]
    passed.append('two_frame_gap_accepted_with_true_elapsed_time')
    long_gap=[p for p in rows if p['frame_id'] not in (3,4)]
    _,d=run(long_gap)
    assert next(p for p in d['centers'] if p['frame_id']==5)['reason']=='gap_support_unavailable'
    passed.append('three_frame_gap_marks_missing_support')
    weak=[dict(p,confidence=.749999) for p in rows]
    assert run(weak)[1]['valid_points']==0
    passed.append('original_confidence_gate_preserved')
    actual_times=[dict(p,timestamp_sec=20+p['timestamp_sec']) for p in rows]
    assert [p['frame_id'] for p in run(actual_times)[0]]==[5]
    passed.append('timestamp_origin_does_not_change_event')
    for bad in [rows[::-1], [rows[0],dict(rows[1],timestamp_sec=0)]]:
        try:run(bad)
        except ValueError:pass
        else:raise AssertionError('invalid clock accepted')
    passed.append('invalid_order_and_time_rejected')
    positions=[]
    for f in range(20):
        if f<=3:x,y=900+10*f,300
        elif f<=11:x,y=930,300+10*(f-3)
        else:x,y=930-10*(f-11),380
        positions.append((x,y))
    events,d=run(path(positions))
    assert [p['frame_id'] for p in events]==[3]
    assert [p['frame_id'] for p in d['suppressed_gap']]==[11]
    passed.append('chronological_ten_frame_gap_preserved')
    spike=[dict(p) for p in line];spike[5]['y']+=100
    assert [p['frame_id'] for p in run(spike)[0]]==[5]
    passed.append('known_limitation_isolated_spike_selected')
    curve=path([(900+10*f,100+2*f*f) for f in range(16)])
    curve_events,_=run(curve)
    assert [p['frame_id'] for p in curve_events]==[1]
    passed.append('known_limitation_constant_curvature_boundary_selected')
    assert run([])[0]==[] and run(rows[:2])[0]==[]
    passed.append('empty_and_insufficient_observations')
    # Import the real lifecycle without pretending to run unavailable OpenCV.
    stub=types.ModuleType('participant.ball_detector')
    def unusable(*a,**k):raise AssertionError('real detector preparation is outside this local check')
    stub.BallDetector=unusable
    sys.modules['participant.ball_detector']=stub
    from participant.solution_e03 import Solution
    from core.types import VideoMeta
    class RecordedDetector:
        def reset(self):self.calls=0
        def detect(self,frame,w,h):
            f=self.calls;self.calls+=1
            if f==0:return dict(x=50,y=50,conf=1)  # deliberately nonempty blank prefill
            p=rows[f-1]
            return dict(x=p['x'],y=p['y'],conf=p['confidence'])
    sol=Solution();sol.det=RecordedDetector()
    for source in ('manifest','pts'):
        meta=VideoMeta(source,'unused', '0度',25,1920,1080,len(rows))
        sol.reset(meta)
        for f in range(meta.n_frames):
            frame_meta=dict(frame_id=f,width=1920,height=1080,pts=None if source=='manifest' else 10+f/25)
            assert sol.process_frame(None,frame_meta)==[]
        final=sol.finish_video(meta)
        assert [p.frame_id for p in final]==[5]
        assert sol.det.calls==len(rows)  # no tail detector call
        assert sol.observations[0]['frame_id']==0 and sol.observations[-1]['frame_id']==len(rows)-2
        assert sol.finish_video(meta)==[]
        assert sol.event_diagnostics['timestamp_source']==('manifest_frame_clock' if source=='manifest' else 'provided_pts_seconds')
    passed.append('real_lifecycle_lag_clock_reset_no_tail_double_finish')
    meta=VideoMeta('invalid','unused','0度',25,1920,1080,len(rows));sol.reset(meta)
    sol.process_frame(None,dict(frame_id=0,width=1920,height=1080,pts=None))
    try:sol.process_frame(None,dict(frame_id=1,width=1920,height=1080,pts=.04))
    except ValueError:pass
    else:raise AssertionError('mixed timestamp sources accepted')
    passed.append('mixed_clock_source_rejected')
    output=dict(status='ok',passed=passed,n_checks=len(passed),
        new_inference=False,prepare_tested=False,opencv_import_stub_used=True,
        known_limitations=['single-point spike creates event','constant curvature can create boundary event'])
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',encoding='utf8') as f:json.dump(output,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps(output,ensure_ascii=False))


if __name__=='__main__':main()
