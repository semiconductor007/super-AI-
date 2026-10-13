"""Actual CPU ONNX calls on fixed consecutive source frames; no event GT."""
from datetime import datetime,timezone,timedelta
import argparse,hashlib,json
from pathlib import Path
from types import SimpleNamespace
import sys
import cv2
import numpy as np
from PIL import Image,ImageDraw

exp=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--run-id',required=True)
args=ap.parse_args();root=args.data_root
sys.path.insert(0,str(exp/'versions/v003/participant/pingpang'))
from participant.e06_v003.segmenter import Segmenter,ONNX_SHA
from participant.e06_v003.surface import from_probability,signature,changed
from participant.e06_v003.state import region_at
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.now(timezone(timedelta(hours=8))).isoformat()
run=exp/'runs'/args.run_id;run.mkdir(parents=True,exist_ok=False)
started=now();cfg=json.loads((exp/'versions/v003/participant/pingpang/participant/e06_v003/config.json').read_text(encoding='utf8'))
onnx=root/'experiments/20261013_e06_segmentation_probe/runs/onnx_v1/table_surface.onnx'
model=Segmenter(onnx,providers=['CPUExecutionProvider']);images={};inputs={};scene_changes={}
frame_dir=root/'团队标注_20261003/B_标注包/frames/16__16_001'
train=[]
for fid in (0,12,24):
    p=frame_dir/f'{fid:06d}.jpg';inputs[str(p)]=sha(p)
    train.append((fid,np.asarray(Image.open(p).convert('RGB'))))
images['train_16_001']=train
video=root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4';inputs[str(video)]=sha(video)
cap=cv2.VideoCapture(str(video));external=[];previous=None;cuts=[]
for fid in range(25):
    ok,bgr=cap.read();assert ok
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);sig=signature(rgb)
    if changed(previous,sig,cfg):cuts.append(fid)
    previous=sig
    if fid in (0,12,24):external.append((fid,rgb))
cap.release();images['external_half_scene']=external;scene_changes['external_first25_frames']=cuts
rows=[];comparisons=[];cards=[];checks=[]
for name,frames in images.items():
    samples=[]
    for fid,rgb in frames:
        h,w=rgb.shape[:2];model_rgb=cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR)
        prob=model.probability(model_rgb);np.save(run/f'{name}_{fid}_probability.npy',prob)
        native=from_probability(rgb,prob,fid,cfg)
        small=from_probability(model_rgb,prob,fid,cfg);scale=np.array([w/640,h/320])
        if small['region'] is not None:
            small['region']=(np.asarray(small['region'])*scale).tolist();small['uncertainty_px']*=float(max(scale))
        if small.get('proposal') is not None:small['proposal']=(np.asarray(small['proposal'])*scale).tolist()
        assert native['state']==small['state'] and native['reason']==small['reason']
        if native['region'] is not None:assert np.allclose(native['region'],small['region'],atol=1e-5)
        checks.append(f'{name}/{fid}: exact stored model input and restored geometry')
        if name=='train_16_001' and fid==0:
            old=root/'experiments/20261013_e06_segmentation_probe/runs/fixed_images_v3/author_uint8/16_001_probability.npy'
            diff=float(np.abs(prob-np.load(old)).max());assert diff<2e-4
            comparisons.append(dict(image_id='16_001_frame0',max_abs_previous_torch_difference=diff,mask_flips=int(((prob>.8)!=(np.load(old)>.8)).sum())))
        samples.append(native)
        image=Image.fromarray(rgb).resize((640,360));draw=ImageDraw.Draw(image)
        if native.get('proposal'):
            q=[(x*640/w,y*360/h) for x,y in native['proposal']]
            draw.line(q+[q[0]],fill='lime' if native['state']=='usable' else 'orange',width=3)
        header=Image.new('RGB',(640,36),'#202020');ImageDraw.Draw(header).text((8,10),f'{name}/{fid} {native["state"]}: {native["reason"]}',fill='white')
        card=Image.new('RGB',(640,396));card.paste(header);card.paste(image,(0,36));cards.append(card)
    h,w=frames[0][1].shape[:2];meta=SimpleNamespace(width=w,height=h,fps=25,n_frames=50)
    prior=region_at(18,samples,[],meta,cfg)
    rows.append(dict(source=name,samples=samples,event_frame18_prior=prior,consecutive_mask_outputs=True,contact_GT_used=False))
canvas=Image.new('RGB',(1920,792))
for i,card in enumerate(cards):canvas.paste(card,(i%3*640,i//3*396))
canvas.save(run/'overview.png')
summary=dict(status='ok',exit_code=0,started_at=started,finished_at=now(),onnx_sha256=ONNX_SHA,
    actual_onnx_forwards=6,providers=model.providers,checks=checks,rows=rows,comparisons=comparisons,
    scene_changes=scene_changes,inputs=inputs,contact_GT_used=False,training_runs=0,server_access=False,
    fps_claim=False,full_video_ball_inference=False)
(run/'results.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf8')
(run/'run_status.json').write_text(json.dumps({k:v for k,v in summary.items() if k not in ('rows','checks','comparisons','inputs')},indent=2)+'\n',encoding='utf8')
(run/'exit_code.txt').write_text('0\n',encoding='utf8')
print(json.dumps(dict(forwards=6,sources=[dict(source=r['source'],sample_states=[p['state'] for p in r['samples']],prior=r['event_frame18_prior']['state']) for r in rows],scene_changes=scene_changes,comparisons=comparisons)))
