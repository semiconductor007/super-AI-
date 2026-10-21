"""Inspect only allowed videos whose raw-observation probe triggered."""
import hashlib
import json
from pathlib import Path
import sys

import cv2
from PIL import Image, ImageDraw

from allowed_data import select_objects

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
run=EXP/'runs'/sys.argv[1]
triggers=json.loads((run/'training_triggers.json').read_text(encoding='utf8'))
split=json.loads((ROOT/'experiments/20261016_event_verifier/analysis/split.json').read_text(encoding='utf8'))
roles={v:role for role,families in split['families'].items() for fam in families for v in fam['video_ids']}
targets={r['video_id'] for r in triggers}
assert all(roles[v]=='train' for v in targets)
metadata=list(select_objects(ROOT/'experiments/20261016_event_verifier/prepared/dataset.json',
                             'videos',targets,set(roles)-targets))
summary=[]
for v in metadata:
    vid=v['video_id'];assert roles[vid]=='train'
    native=ROOT/'团队标注_20261003/C_标注包/videos'/f'{vid[:2]}__{vid}.mp4'
    if not native.is_file():raise FileNotFoundError('Need original allowed video: '+vid)
    digest=hashlib.sha256(native.read_bytes()).hexdigest()
    assert digest==v['video_sha256'],'Annotation package video is not the original'
    rows=[r for r in triggers if r['video_id']==vid]
    selected=sorted({r['canonical_frame'] for r in rows})
    sheet=Image.new('RGB',(1100,len(selected)*280),'white')
    draw=ImageDraw.Draw(sheet)
    cap=cv2.VideoCapture(str(native))
    for j,cf in enumerate(selected):
        row=next(r for r in rows if r['canonical_frame']==cf)
        nf=v['mapping'][cf]['native_frame_id']
        cap.set(cv2.CAP_PROP_POS_FRAMES,nf)
        ok,bgr=cap.read()
        if not ok:raise RuntimeError(f'Decode failed: {vid} frame {nf}')
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        point=(row['event']['x']*im.width/1920,row['event']['y']*im.height/1080)
        marked=im.copy();md=ImageDraw.Draw(marked)
        md.ellipse((point[0]-10,point[1]-10,point[0]+10,point[1]+10),outline='red',width=2)
        sheet.paste(marked.resize((480,270)),(0,j*280))
        x,y=point
        crop=im.crop((round(x)-40,round(y)-40,round(x)+40,round(y)+40)).resize((240,240))
        cd=ImageDraw.Draw(crop);cd.ellipse((116,116,124,124),outline='red',width=1)
        sheet.paste(crop,(500,j*280+25))
        draw.text((760,j*280+25),f'{vid}, canonical={cf}, native={nf}',fill='black')
        draw.text((760,j*280+50),f'native XY={x:.2f},{y:.2f}',fill='black')
    cap.release()
    out=run/f'{vid}_review.jpg';sheet.save(out)
    summary.append(dict(video_id=vid,video_path=str(native.relative_to(ROOT)),sha256=digest,
                        canonical_frames=selected,contact_sheet=out.name))
(run/'review_inputs.json').write_bytes((json.dumps(summary,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
print(json.dumps(summary,ensure_ascii=False,indent=2))
