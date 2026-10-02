"""Compact case evidence and CPU video contact sheets for architecture review."""
import json,math,sys
from pathlib import Path
import cv2
import numpy as np
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_architecture_review'
DATA=ROOT/'participant/pingpang/public_data';BASE=ROOT/'experiments/20261002_sg_timefit/runs/full_control/outputs'
def read(p):return json.loads(p.read_text())
def main():
    out=EXP/'analysis/visual_review';out.mkdir(exist_ok=True)
    videos={v['video_id']:v for v in read(DATA/'manifest.json')['videos']}
    fns=read(EXP/'analysis/fn_cases.json');fps=read(EXP/'analysis/fp_cases.json');compact=[];cases=[]
    for i,g in enumerate(fns,1):
        detail=dict(id=f'FN{i:02}',video_id=g['video_id'],frame_id=g['frame_id'],angle=g['angle'],stage=g['first_unavailable_stage'],clip_frames=videos[g['video_id']]['n_frames'],stage_frames={k:v for k,v in g['coverage'].items() if not k.startswith('pretrained')},nearby=g['neighbors'])
        if g['first_unavailable_stage']=='final':
            d=read(BASE/'diagnostics'/f"{g['video_id']}_events.json")
            blockers={p['stage_evidence']['blocked_by'] for p in g['neighbors'] if p['frame_id'] in g['coverage']['wrist_candidates'] and 'blocked_by' in p['stage_evidence']}
            detail['blockers']=[e for e in d['events'] if e['frame_id'] in blockers]
        compact.append(detail);cases.append(dict(id=f'FN{i:02}',type='FN',**g))
    for i,p in enumerate(fps,1):cases.append(dict(id=f'FP{i:02}',type='FP',**p))
    (EXP/'analysis/fn_compact.json').write_text(json.dumps(compact,ensure_ascii=False,indent=2))
    # Cache only frames needed for contact sheets; no GPU and no model execution.
    decoded={};tracks={}
    for vid in sorted({c['video_id'] for c in cases}):
        v=videos[vid];needed={max(0,min(v['n_frames']-1,c['frame_id']+offset)) for c in cases if c['video_id']==vid for offset in (-2,0,2)}
        cap=cv2.VideoCapture(str(DATA/v['path']));frames={};fid=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            if fid in needed:frames[fid]=frame
            fid+=1
        cap.release();assert needed<=set(frames),vid
        decoded[vid]=frames;tracks[vid]=[json.loads(x) for x in (BASE/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
    pages=[]
    for start in range(0,len(cases),5):
        chunk=cases[start:start+5];canvas=np.full((len(chunk)*280,1152,3),245,dtype=np.uint8)
        for ri,c in enumerate(chunk):
            vid=c['video_id'];v=videos[vid];cx,cy=c['x'],c['y']
            # 960x540 source crop provides motion/table/player context.
            left=int(np.clip(cx-480,0,v['width']-960));top=int(np.clip(cy-270,0,v['height']-540))
            reason=c.get('first_unavailable_stage',c.get('category',''))
            label=f"{c['id']} {vid} anchor={c['frame_id']} {reason}"
            cv2.putText(canvas,label,(8,ri*280+20),cv2.FONT_HERSHEY_SIMPLEX,.53,(15,15,15),1,cv2.LINE_AA)
            for ci,offset in enumerate((-2,0,2)):
                fid=max(0,min(v['n_frames']-1,c['frame_id']+offset));image=decoded[vid][fid][top:top+540,left:left+960].copy()
                # Magenta: static event-coordinate reference, not GT ball on other frames.
                cv2.drawMarker(image,(round(cx-left),round(cy-top)),(255,0,255),cv2.MARKER_CROSS,24,2)
                p=tracks[vid][fid]
                if p['visible']:cv2.circle(image,(round(p['x']-left),round(p['y']-top)),12,(0,255,255),2)
                image=cv2.resize(image,(384,216));cv2.putText(image,f'frame {fid}',(6,18),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),2,cv2.LINE_AA)
                canvas[ri*280+30:ri*280+246,ci*384:(ci+1)*384]=image
            cv2.putText(canvas,'Magenta = fixed event reference; Yellow = detector at displayed frame',(8,ri*280+266),cv2.FONT_HERSHEY_SIMPLEX,.46,(20,20,20),1,cv2.LINE_AA)
        name=f'cases_{start//5+1:02}.jpg';cv2.imwrite(str(out/name),canvas,[cv2.IMWRITE_JPEG_QUALITY,92]);pages.append(dict(path=name,cases=[c['id'] for c in chunk]))
    (out/'index.json').write_text(json.dumps(pages,indent=2))
    print(json.dumps([dict(id=r['id'],video=r['video_id'],frame=r['frame_id'],stage=r['stage'],clip_frames=r['clip_frames'],matching_original_frames=r['stage_frames']['selected_observations'],blockers=r.get('blockers',[])) for r in compact],ensure_ascii=False,indent=2))
    print('Contact sheets:',len(pages))

if __name__=='__main__':main()
