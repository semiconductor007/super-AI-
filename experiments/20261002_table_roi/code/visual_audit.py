from pathlib import Path
import json,cv2,numpy as np
P=Path('/mnt/storage/experiments/20261002_table_roi')
D=Path('/participant/pingpang/public_data')
R=Path('/mnt/storage/experiments/20261002_event_diagnosis/runs/full_impulse/outputs')
manifest=json.loads((D/'manifest.json').read_text())['videos']
score=json.loads((R/'score.json').read_text())
pred=[dict(json.loads(l),_line=i+1) for i,l in enumerate((R/'predictions.jsonl').read_text().splitlines())]
by_score={v['video_id']:v for v in score['per_video']}
cards=[];examples=[]
for v in manifest:
    cap=cv2.VideoCapture(str(D/v['path']));ok,frame=cap.read()
    if not ok:raise RuntimeError(v['video_id'])
    cv2.imwrite(str(P/'analysis'/f"{v['video_id']}_frame0.png"),frame)
    canvas=frame.copy()
    tp={m['prediction_line'] for m in by_score[v['video_id']]['matches']}
    for p in pred:
        if p['video_id']!=v['video_id']:continue
        color=(0,230,0) if p['_line'] in tp else (0,0,255)
        cv2.circle(canvas,(round(p['x']),round(p['y'])),10,color,3)
        cv2.putText(canvas,str(p['frame_id']),(round(p['x'])+10,round(p['y'])),cv2.FONT_HERSHEY_SIMPLEX,.7,color,2)
    card=cv2.resize(canvas,(640,360));title=np.zeros((40,640,3),np.uint8)
    s=by_score[v['video_id']]
    cv2.putText(title,f"{v['video_id']} {v['angle'].replace('度','deg')} TP{s['tp']} FP{s['fp']} FN{s['fn']}",(8,28),cv2.FONT_HERSHEY_SIMPLEX,.65,(255,255,255),2)
    cards.append(np.vstack([title,card]))
    fp=[p for p in pred if p['video_id']==v['video_id'] and p['_line'] in s['fp_prediction_lines']]
    if fp:
        p=fp[0];cap.set(cv2.CAP_PROP_POS_FRAMES,p['frame_id']);ok,f=cap.read()
        if ok:
            cv2.circle(f,(round(p['x']),round(p['y'])),14,(0,0,255),3)
            cv2.putText(f,f"{v['video_id']} FP frame{p['frame_id']}",(20,40),cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)
            cv2.imwrite(str(P/'analysis'/f"{v['video_id']}_fp_example.png"),f)
            examples.append(dict(video_id=v['video_id'],frame_id=p['frame_id'],x=p['x'],y=p['y']))
    cap.release()
sheet=np.vstack([np.hstack(cards[i:i+3]) for i in range(0,len(cards),3)])
cv2.imwrite(str(P/'analysis'/'overview.png'),sheet)
(P/'analysis'/'fp_examples.json').write_text(json.dumps(examples,indent=2))
print('saved',len(cards),'views')

