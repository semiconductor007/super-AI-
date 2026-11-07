"""Check inference reuse and native-frame alignment of the optional live tap."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
BASE = ROOT/'experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang'
sys.path.insert(0,str(BASE))
import participant
participant.__path__.append(str(EXP/'versions/v001/participant/pingpang/participant'))
from participant.ball_detector import BallDetector, IN_H, IN_W, SCORE_TH
from participant.channel_adaptation_v001.channel_detector import ChannelDetector

path = ROOT/'experiments/20261107_pose_decode_channels/versions/v001/participant/pingpang/participant/ball_channel_fallback_v001/selector.py'
spec = importlib.util.spec_from_file_location('unchanged_channel_selector',path)
selector = importlib.util.module_from_spec(spec)
spec.loader.exec_module(selector)


def decode(heat,w,h):
    mask=heat>SCORE_TH
    if not mask.any(): return None
    ys,xs=np.nonzero(mask); weights=heat[ys,xs].astype(np.float64)
    return dict(x=float((xs*weights).sum()/weights.sum())*w/IN_W,
                y=float((ys*weights).sum()/weights.sum())*h/IN_H,conf=float(heat[mask].max()))


def main():
    count,checks=7,[]
    for width,height in ((1920,1080),(1280,720)):
        heats=[]
        for fid in range(count):
            heat=np.zeros((1,3,IN_H,IN_W),np.float32)
            for c in range(3):
                heat[0,c,20+fid+c,40+fid*2+c]=.9
                heat[0,c,20+fid+c,41+fid*2+c]=.8
            if fid in (2,3,5): heat[0,1]*=.5
            heats.append(heat)
        counter=[0]
        def infer(_):
            result=heats[counter[0]]; counter[0]+=1; return result
        owner=SimpleNamespace(current_input_frame=0,observations=[])
        tap=ChannelDetector(BallDetector(infer,'unused'),owner)
        points=[0.,.031,.07,.106,.147,.179,.224]
        video=dict(clip_id='fixture',frame_count=count,pts_seconds=points)
        reference={f:dict(native_frame=f,native_pts_seconds=points[f],samples=[]) for f in range(count)}
        for fid in range(count):
            owner.current_input_frame=fid
            value=tap.detect(np.zeros((36,64,3),np.uint8),width,height)
            assert value==decode(heats[fid][0,1],width,height)
            owner.observations.append(dict(input_frame=fid,native_frame=fid-1 if fid else None,
                native_pts_seconds=points[fid-1] if fid else None,center_is_padding=fid==0,detection=value))
            for c in range(3):
                frame=fid-2+c
                if frame>=0: reference[frame]['samples'].append(dict(channel=c,all_pixel=decode(heats[fid][0,c],width,height)))
        actual,ar=selector.replace_observations(video,owner.observations,tap.native_records(video))
        expected,er=selector.replace_observations(video,owner.observations,list(reference.values()))
        assert actual==expected and ar['changes']==er['changes']
        assert counter[0]==count and tap.last_heat is None
        tap.reset(); assert tap.rows=={} and tap.last_heat is None
        checks.append(dict(width=width,height=height,forward_calls=count,replacement_frames=[r['native_frame'] for r in ar['changes']]))
    output=EXP/'analysis/live_channel_capture_checks_v001.json'
    output.write_text(json.dumps(dict(passed=True,checks=checks,original_ch1_exact=True,
        same_frame_fallback_exact=True,nonuniform_pts_preserved=True,no_extra_visual_forward=True,
        heat_tensor_not_retained=True,reset_clears_records=True,real_video_forward=False),indent=2)+'\n',encoding='utf-8')
    print('Live channel capture: original ch1, same-frame fallback, irregular PTS, reset and forward count passed')


if __name__=='__main__': main()
