"""Fixed geometry and incomplete-evidence regressions. No event GT/score."""
import json,hashlib,sys
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def main():
    out=EXP/'runs/geometry_v1';out.mkdir(parents=True,exist_ok=False);started=now()
    sys.path.insert(0,str(EXP/'versions/v004/participant/pingpang'))
    from participant.e06_v004.envelope import from_probability,pool
    cfg=load(EXP/'versions/v004/participant/pingpang/participant/e06_v004/config.json')
    previous=ROOT/'experiments/20261013_e06_segmentation_probe';expected=load(previous/'runs/fixed_images_v3/results.json')['inputs']
    images=[];identity={}
    for row in load(ROOT/'experiments/20261013_e06_v002_trial/analysis/training_selection.json'):
        p=Path(row['local_frame']);assert sha(p)==expected[str(p)];identity[str(p)]=sha(p)
        images.append((row['video_id'],np.asarray(Image.open(p).convert('RGB'))))
    video=ROOT/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4';assert sha(video)==expected[str(video)];identity[str(video)]=sha(video)
    cap=cv2.VideoCapture(str(video))
    for i in range(13):ok,frame=cap.read()
    cap.release();assert ok;images.append(('external_half_scene_f12',cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
    cases=[];challenges=[];cards=[]
    for name,rgb in images:
        p=previous/f'runs/fixed_images_v3/author_uint8/{name}_probability.npy';identity[str(p)]=sha(p);prob=np.load(p)
        r=from_probability(rgb,prob,0,cfg);pooled=pool([dict(r,frame_id=f) for f in (0,12,24)],cfg)
        cases.append(dict(image_id=name,result=r,synthetic_same_image_pool=pooled))
        variants={'empty':np.zeros_like(prob)};ys,xs=np.nonzero(prob>cfg['mask_threshold'])
        if len(xs):
            for axis,values in [('x',xs),('y',ys)]:
                split=int(np.median(values));q=prob.copy()
                if axis=='x':q[:,split:]=0
                else:q[split:,:]=0
                variants['half_'+axis]=q
            q=prob.copy();x0,x1=np.percentile(xs,[35,65]).astype(int);y0,y1=np.percentile(ys,[35,65]).astype(int);q[y0:y1+1,x0:x1+1]=0
            variants['interior_occlusion']=q
        for variant,pv in variants.items():
            s=from_probability(rgb,pv,0,cfg);prior=pool([dict(s,frame_id=f) for f in (0,12,24)],cfg)
            # Counterexample only: true RGB fixed, known full-mask positive
            # support withheld from candidate. This is not independent GT.
            missing=0
            if prior['state']=='supported':
                q=np.asarray(prior['region'],np.float32)/np.array([rgb.shape[1]/640,rgb.shape[0]/320])
                raster=np.zeros((320,640),np.uint8);cv2.fillConvexPoly(raster,np.rint(q).astype(np.int32),1)
                band=prior['uncertainty_px']*320/rgb.shape[0]
                outside=cv2.distanceTransform(1-raster,cv2.DIST_L2,3)>band
                missing=int((outside&(prob>cfg['mask_threshold'])).sum())
            challenges.append(dict(image_id=name,variant=variant,synthetic=True,state=prior['state'],reason=prior['reason'],
                positive_pixels_excluded_beyond_band=missing,safety_pass=prior['state']!='supported' or missing==0,result=s))
        im=Image.fromarray(rgb).resize((640,360));d=ImageDraw.Draw(im)
        if r['region']:
            pts=[(x*640/rgb.shape[1],y*360/rgb.shape[0]) for x,y in r['region']];d.line(pts+[pts[0]],fill='cyan',width=2)
        card=Image.new('RGB',(640,392),'#202020');card.paste(im,(0,32));ImageDraw.Draw(card).text((6,6),name+' '+r['state']+' '+r['reason'],fill='white');card.save(out/(name+'.png'));cards.append(card)
    sheet=Image.new('RGB',(1920,392*((len(cards)+2)//3)))
    for i,card in enumerate(cards):sheet.paste(card,(i%3*640,i//3*392))
    sheet.save(out/'overview.png')
    violations=[r for r in challenges if not r['safety_pass']]
    summary=dict(images=len(cases),supported=sum(r['result']['state']=='supported' for r in cases),
        uncertain=sum(r['result']['state']=='uncertain' for r in cases),unavailable=sum(r['result']['state']=='unavailable' for r in cases),
        synthetic_challenges=len(challenges),unsafe_synthetic= len(violations),unsafe_cases=[dict(image_id=r['image_id'],variant=r['variant'],excluded=r['positive_pixels_excluded_beyond_band']) for r in violations],
        numerical_safety_gate_pass=not violations,temporal_scene_gate_tested=False,model_forwards=0,training_runs=0,server_access=False,
        qualification='fixed previously examined development sources; same-image repetition tests persistent error, not natural temporal evidence')
    dump(out/'results.json',dict(summary=summary,cases=cases,challenges=challenges));dump(out/'input_identity.json',identity)
    dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=started,finished_at=now(),**summary));(out/'exit_code.txt').write_text('0\n',encoding='utf8')
    (out/'run.log').write_text(json.dumps(summary)+'\n',encoding='utf8');print(json.dumps(summary))
if __name__=='__main__':main()
