"""Paired event comparison on unchanged saved ball tracks. No speed claims."""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0,'/participant/pingpang')
sys.path.insert(0,'/mnt/storage/experiments/blurball_20260929/code/scoring')
from score import load_events, score_events, prf
from roi_events import detect_impulses
from table_runtime import TableLocator

EXP=Path(__file__).resolve().parents[1]
DATA=Path('/participant/pingpang/public_data')
OLD=Path('/mnt/storage/experiments/20261002_event_diagnosis/runs/full_impulse/outputs')


def main():
    import torch
    torch.set_num_threads(4);cv2.setNumThreads(1)
    output=EXP/'runs/cached_roi'
    output.mkdir(parents=True,exist_ok=False)
    videos=json.loads((DATA/'manifest.json').read_text())['videos']
    by_id={v['video_id']:v for v in videos}
    gt=load_events(DATA/'gt_public.jsonl',by_id,ground_truth=True)
    locator=TableLocator()
    records=[];details=[];panels=[]
    for v in videos:
        vid=v['video_id']
        cap=cv2.VideoCapture(str(DATA/v['path']))
        frames=[]
        for index in range(25):
            ok,frame=cap.read()
            if not ok:
                break
            if index in (0,12,24):
                frames.append(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        cap.release()
        bounds,table=locator.locate(frames)
        raw=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        track=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,
                           p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        baseline,_=detect_impulses(track)
        expected=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text())['events']
        assert baseline==expected, f'Unfiltered replay mismatch {vid}'
        events,diagnostics=detect_impulses(track,bounds)
        records.extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
        details.append(dict(video_id=vid,angle=v['angle'],bounds=bounds,
                            table=table,events=events,diagnostics=diagnostics))
        image=Image.fromarray(frames[0])
        draw=ImageDraw.Draw(image)
        if bounds:
            draw.rectangle(tuple(bounds),outline=(255,255,0),width=5)
        for e in baseline:
            x,y=e['x'],e['y'];color=(255,60,60)
            if any(e['frame_id']==p['frame_id'] for p in events):
                color=(70,255,90)
            draw.ellipse((x-7,y-7,x+7,y+7),outline=color,width=4)
        image.thumbnail((640,360))
        panel=Image.new('RGB',(640,390),'white');panel.paste(image,(0,30))
        ImageDraw.Draw(panel).text((8,8),f'{vid}: {len(baseline)} -> {len(events)}, ROI={bounds is not None}',fill='black')
        panels.append(panel)
        print(vid,len(baseline),'->',len(events),'bounds',bounds,flush=True)
    predictions=output/'predictions.jsonl'
    predictions.write_text(''.join(json.dumps(p)+'\n' for p in records))
    pred=load_events(predictions,by_id)
    rows=[dict(video_id=v['video_id'],angle=v['angle'],**score_events(pred[v['video_id']],gt[v['video_id']])) for v in videos]
    angles=[]
    for angle in ['0度','45度','90度']:
        group=[row for row in rows if row['angle']==angle]
        angles.append(dict(angle=angle,**prf(**{k:sum(row[k] for row in group) for k in ('tp','fp','fn')})))
    result=dict(scope='Paired cached ball tracks: independent public accuracy only; no runtime score',
                per_angle=angles,accuracy_out_of_75=sum(25*row['f1'] for row in angles),
                per_video=rows,table_fallback_videos=sum(d['bounds'] is None for d in details),
                frozen_model_provenance=locator.provenance,unfiltered_exact_replay_verified=True)
    (output/'score_accuracy_only.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    (output/'table_diagnostics.json').write_text(json.dumps(details,indent=2))
    sheet=Image.new('RGB',(1920,390*5),'white')
    for i,panel in enumerate(panels):
        sheet.paste(panel,((i%3)*640,(i//3)*390))
    sheet.save(EXP/'analysis/roi_overview.png')
    print(json.dumps({k:result[k] for k in ('per_angle','accuracy_out_of_75','table_fallback_videos')},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
