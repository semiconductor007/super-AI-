"""Synthetic challenge gate frozen before the real-image probe. No public GT."""
import json
import argparse
import math
from pathlib import Path
from datetime import datetime
import cv2
import numpy as np
from probe import event_evidence,CONFIG

EXP=Path(__file__).resolve().parents[1]
def save(p,x):p.write_bytes((json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())

def scene(kind):
    width,height=960,540;gray={};raw={};regs={}
    for f in range(-10,11):
        image=np.full((270,480),40,np.uint8)
        # Repeated static bright structural features, all within plausible table space.
        for x in range(155,326,5):
            cv2.circle(image,(x,135),2,200,-1)
            cv2.line(image,(x,133),(x,137),200,1)
        x=480+10*f;y=270
        if kind=='slow_turn':x=480+.05*f*f
        if kind in ['real_bright_ball','real_blur','occluded_ball','equal_marking_ball']:
            value=201 if kind=='equal_marking_ball' else 240
            if kind=='real_blur':cv2.ellipse(image,(int(x/2),int(y/2)),(4,1),25,0,360,value,-1)
            else:cv2.circle(image,(int(x/2),int(y/2)),2,value,-1)
        if kind=='occluded_ball' and abs(f)<=1:
            cv2.rectangle(image,(int(x/2)-5,130),(int(x/2)+5,140),70,-1)
        dx=2*f if kind=='camera_translation' else 0
        if dx:
            image=cv2.warpAffine(image,np.array([[1,0,dx/2],[0,1,0]],np.float32),(480,270),borderValue=40)
        gray[f]=image;raw[f]=dict(x=x+dx,y=y,conf=.95)
        regs[f]=dict(status='accepted',reason='registration_pass',stats=dict(holdout_p75_px=0.),H_source_to_reference=[[1,0,-dx],[0,1,0],[0,0,1]])
    event=dict(frame_id=0,x=raw[0]['x'],y=270)
    if kind=='unknown_registration':regs.pop(0)
    if kind=='uncertain_registration':regs[0]['stats']['holdout_p75_px']=5.
    if kind=='boundary_context':gray={f:a for f,a in gray.items() if f>=0}
    return event,raw,regs,gray,width,height

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',default='synthetic_v002');args=ap.parse_args()
    out=EXP/'runs'/args.run_id;out.mkdir(parents=True,exist_ok=False)
    rows=[];start=datetime.now().astimezone().isoformat();cv2.setNumThreads(1)
    cases=[('static_feature_switch',True),('camera_translation',True),('real_bright_ball',False),('real_blur',False),
           ('slow_turn',False),('occluded_ball',False),('unknown_registration',False),('uncertain_registration',False),
           ('boundary_context',False),('equal_marking_ball',False)]
    for name,should_reject in cases:
        evidence=event_evidence(*scene(name))
        rows.append(dict(case=name,expected_proposal_reject=should_reject,passed=evidence['proposal_reject']==should_reject,evidence=evidence))
    protected=event_evidence(*scene('static_feature_switch'),direct_z=True)
    rows.append(dict(case='direct_z_protected',expected_proposal_reject=False,passed=not protected['proposal_reject'],evidence=protected))
    result=dict(status='ok' if all(r['passed'] for r in rows) else 'rejected_for_candidate_use',checks=rows,
                started_at=start,finished_at=datetime.now().astimezone().isoformat(),model_forwards=0,
                failures=[r['case'] for r in rows if not r['passed']],scope='Synthetic feasibility challenges, not generalization evidence. No threshold changes allowed after this gate.')
    save(out/'result.json',result);save(out/'run_status.json',dict(status='ok',exit_code=0,verdict=result['status'],checks_executed=len(rows)))
    (out/'exit_code.txt').write_bytes(b'0\n')
    for r in rows:print(r['case'],'PASS' if r['passed'] else 'UNSAFE',r['evidence']['state'])
    print('VERDICT',result['status'])

if __name__=='__main__':main()
