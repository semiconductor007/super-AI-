"""Read-only public residual diagnosis; never supplies labels to inference."""
import collections
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageDraw

ROOT=Path('/mnt/storage')
DATA=ROOT/'participant/pingpang/public_data'
OLD=ROOT/'experiments/20261002_table_roi/runs/full_roi/outputs'
EXP=ROOT/'experiments/20261002_contact_geometry'


def main():
    (EXP/'analysis').mkdir(parents=True,exist_ok=True)
    (EXP/'logs').mkdir(exist_ok=True)
    score=json.loads((OLD/'score.json').read_text())
    gt=[json.loads(line) for line in (DATA/'gt_public.jsonl').read_text().splitlines()]
    preds=[json.loads(line) for line in (OLD/'predictions.jsonl').read_text().splitlines()]
    videos={v['video_id']:v for v in json.loads((DATA/'manifest.json').read_text())['videos']}
    rows=[];panels=[]
    for video in score['per_video']:
        vid=video['video_id']
        track=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        d=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text())['diagnostics']
        for line in video['fp_prediction_lines']:
            p=preds[line-1];fid=p['frame_id']
            valid=[g for g in gt if g['video_id']==vid and g['valid']]
            nearest=min(valid,key=lambda g:abs(g['frame_id']-fid))
            neighbors=[r for r in track if abs(r['frame_id']-fid)<=4]
            visible=[r for r in neighbors if r['visible']]
            offset=fid-nearest['frame_id'];distance=math.hypot(p['x']-nearest['x'],p['y']-nearest['y'])
            row=dict(video_id=vid,frame_id=fid,angle=video['angle'],nearest_gt_frame_offset=offset,
                     nearest_gt_distance=distance,table_bounds=d['table_bounds'],visible_neighbors=len(visible),
                     neighbors=[{k:r[k] for k in ('frame_id','visible','x','y','confidence','blur_angle_deg','blur_length')} for r in neighbors])
            rows.append(row)
        if video['fp_prediction_lines']:
            line=video['fp_prediction_lines'][0];p=preds[line-1];fid=p['frame_id']
            cap=cv2.VideoCapture(str(DATA/videos[vid]['path']))
            frames={}
            for i in range(min(videos[vid]['n_frames'],fid+4)):
                ok,frame=cap.read()
                if not ok:raise RuntimeError(f'Decode failed {vid} {i}')
                if i in (max(0,fid-3),fid,min(videos[vid]['n_frames']-1,fid+3)):frames[i]=frame
            cap.release()
            if d['table_bounds']:
                x1,y1,x2,y2=d['table_bounds']
                bounds=[int(max(0,x1-80)),int(max(0,y1-100)),int(min(1920,x2+80)),int(min(1080,y2+80))]
            else:bounds=[0,0,1920,1080]
            panel=Image.new('RGB',(1200,300),'white')
            for index,(i,frame) in enumerate(frames.items()):
                r=track[i]
                if r['visible']:cv2.circle(frame,(round(r['x']),round(r['y'])),10,(0,0,255),2)
                crop=frame[bounds[1]:bounds[3],bounds[0]:bounds[2]]
                image=Image.fromarray(cv2.cvtColor(crop,cv2.COLOR_BGR2RGB));image.thumbnail((400,260))
                panel.paste(image,(index*400,30))
                ImageDraw.Draw(panel).text((index*400+5,7),f'{vid} FP={fid} shown={i}',fill='black')
            panels.append(panel)
    (EXP/'analysis/residuals.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    summary=dict(false_predictions=len(rows),close_temporal_mismatches=sum(abs(r['nearest_gt_frame_offset'])<=3 and r['nearest_gt_distance']<=50 for r in rows),
                 neighbors_at_least_7=sum(r['visible_neighbors']>=7 for r in rows),
                 offset_histogram=dict(collections.Counter(r['nearest_gt_frame_offset'] for r in rows)))
    (EXP/'analysis/residual_summary.json').write_text(json.dumps(summary,indent=2))
    for start in range(0,len(panels),5):
        subset=panels[start:start+5];sheet=Image.new('RGB',(1200,300*len(subset)),'white')
        for index,panel in enumerate(subset):sheet.paste(panel,(0,index*300))
        sheet.save(EXP/'analysis'/f'contacts_{start//5}.jpg',quality=90)
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
