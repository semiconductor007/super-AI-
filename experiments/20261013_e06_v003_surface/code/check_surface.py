"""Fixed image geometry and deliberately incomplete mask challenges."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import sys


def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    sys.path.insert(0,str(exp/'versions/v003/participant/pingpang'))
    import cv2
    import numpy as np
    from PIL import Image,ImageDraw
    from participant.e06_v003.surface import from_probability,signature,changed
    cfg=load(exp/'versions/v003/participant/pingpang/participant/e06_v003/config.json')
    old=a.data_root/'experiments/20261013_e06_segmentation_probe';previous=load(old/'runs/fixed_images_v3/results.json')
    selections=load(a.data_root/'experiments/20261013_e06_v002_trial/analysis/training_selection.json')
    images=[]
    for p in selections:
        image=Path(p['local_frame']);assert sha(image)==previous['inputs'][str(image)]
        images.append((p['video_id'],np.asarray(Image.open(image).convert('RGB'))))
    video=a.data_root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4';assert sha(video)==previous['inputs'][str(video)]
    cap=cv2.VideoCapture(str(video))
    for f in range(13):ok,bgr=cap.read()
    cap.release();assert ok;images.append(('external_half_scene_f12',cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
    cases=[];cards=[];challenges=[];started=now()
    for name,rgb in images:
        ppath=old/'runs/fixed_images_v3/author_uint8'/(name+'_probability.npy');prob=np.load(ppath)
        result=from_probability(rgb,prob,12 if name.startswith('external') else 0,cfg)
        cases.append(dict(image_id=name,result=result,probability_sha256=sha(ppath)))
        h,w=rgb.shape[:2];im=Image.fromarray(rgb).resize((640,360));draw=ImageDraw.Draw(im)
        if result.get('proposal'):
            q=[(x*640/w,y*360/h) for x,y in result['proposal']];draw.line(q+[q[0]],fill='lime' if result['state']=='usable' else 'orange',width=3)
        header=Image.new('RGB',(640,32),'#202020');ImageDraw.Draw(header).text((6,6),name+' '+result['state']+' '+result['reason'],fill='white')
        card=Image.new('RGB',(640,392));card.paste(header);card.paste(im,(0,32));card.save(run/(name+'.png'));cards.append(card)
        # Counterfactual masks use actual RGB. They are not claimed as natural
        # repeated errors by the segmentation network.
        ys,xs=np.nonzero(prob>cfg['mask_threshold'])
        variants={'empty':np.zeros_like(prob)}
        if len(xs):
            for axis,values in [('x',xs),('y',ys)]:
                mid=int(np.median(values));incomplete=prob.copy()
                if axis=='x':incomplete[:,mid:]=0
                else:incomplete[mid:,:]=0
                variants['half_'+axis]=incomplete
            missing=prob.copy();x0,x1=np.percentile(xs,[35,65]).astype(int);y0,y1=np.percentile(ys,[35,65]).astype(int)
            missing[y0:y1+1,x0:x1+1]=0;variants['interior_occlusion']=missing
        for variant,p in variants.items():
            r=from_probability(rgb,p,0,cfg)
            challenges.append(dict(image_id=name,variant=variant,synthetic_mask=True,state=r['state'],reason=r['reason'],region=r['region']))
    canvas=Image.new('RGB',(1920,392*((len(cards)+2)//3)))
    for i,im in enumerate(cards):canvas.paste(im,(i%3*640,i//3*392))
    canvas.save(run/'overview.png')
    low=('02_007','05_001','09_001','10_001','13_001')
    summary=dict(images=len(cases),usable=sum(p['result']['state']=='usable' for p in cases),
        low_angle_usable=sum(p['result']['state']=='usable' for p in cases if p['image_id'] in low),
        half_mask_usable=[p for p in challenges if p['variant'].startswith('half_') and p['state']=='usable'],
        known_image_pair_cut_detected=changed(signature(images[0][1]),signature(images[5][1]),cfg),
        state_counts={s:sum(p['result']['state']==s for p in cases) for s in ('usable','uncertain','unavailable')},
        cfg_sha256=sha(exp/'versions/v003/participant/pingpang/participant/e06_v003/config.json'),
        new_segmentation_forwards=0,contact_GT_used=False,server_access=False)
    (run/'surface_results.json').write_text(json.dumps(dict(summary=summary,cases=cases,challenges=challenges),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (run/'run_status.json').write_text(json.dumps(dict(status='ok',exit_code=0,started_at=started,finished_at=now(),**summary),indent=2)+'\n',encoding='utf8')
    (run/'exit_code.txt').write_text('0\n',encoding='utf8');print(json.dumps(summary))


if __name__=='__main__':main()
