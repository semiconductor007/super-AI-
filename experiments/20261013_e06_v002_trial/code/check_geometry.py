"""Fixed image feasibility check; no contact GT or scoring is loaded."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from PIL import Image,ImageDraw
import numpy as np


def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    pkg=exp/'versions/v002/participant/pingpang/participant/e06_v002'
    spec=importlib.util.spec_from_file_location('table_geometry',pkg/'table_geometry.py')
    geom=importlib.util.module_from_spec(spec);spec.loader.exec_module(geom)
    cfg=load(pkg/'config.json');selection=load(exp/'analysis/training_selection.json')
    cases=[];cards=[]
    for p in selection:
        image_path=Path(p['local_frame']);rgb=np.asarray(Image.open(image_path).convert('RGB'))
        h,w=rgb.shape[:2];box=p['boxes'][0]
        seed=[box[0]*w/320,box[1]*h/320,box[2]*w/320,box[3]*h/320]
        result=geom.extract_region(rgb,[dict(box=seed,score=1.)],0,cfg)
        row=dict(video_id=p['video_id'],input_path=str(image_path),input_sha256=sha(image_path),
                 coarse_box_source='original training table annotation, optimistic seed; NOT model inference',
                 seed=seed,result=result)
        cases.append(row)
        im=Image.fromarray(rgb).resize((640,360));draw=ImageDraw.Draw(im)
        sx=640/w;sy=360/h
        draw.rectangle([seed[0]*sx,seed[1]*sy,seed[2]*sx,seed[3]*sy],outline='yellow',width=2)
        for q in result['proposals']:
            points=[(x*sx,y*sy) for x,y in q['region']]
            draw.line(points+[points[0]],fill='lime' if q['accepted'] else 'red',width=2)
            if q['internal_crossline']:
                draw.line([(x*sx,y*sy) for x,y in q['internal_crossline']['line']],fill='cyan',width=3)
        header=Image.new('RGB',(640,40),'#202020');ImageDraw.Draw(header).text((6,7),p['video_id']+' '+result['state']+' '+result['reason'],fill='white')
        card=Image.new('RGB',(640,400));card.paste(header);card.paste(im,(0,40));card.save(run/(p['video_id']+'.png'));cards.append(card)
    canvas=Image.new('RGB',(1920,400*4))
    for i,im in enumerate(cards):canvas.paste(im,(i%3*640,i//3*400))
    canvas.save(run/'overview.png')
    summary=dict(images=len(cases),usable=sum(p['result']['state']=='usable' for p in cases),
       uncertain=sum(p['result']['state']=='uncertain' for p in cases),
       unavailable=sum(p['result']['state']=='unavailable' for p in cases),
       cfg_sha256=sha(pkg/'config.json'),source_sha256=sha(pkg/'table_geometry.py'),
       geometry_contact_gt_used=False,detector_inference_runs=0,training_runs=0,server_access=False)
    (run/'geometry_results.json').write_text(json.dumps(dict(summary=summary,cases=cases),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (run/'run_status.json').write_text(json.dumps(dict(status='ok',exit_code=0,**summary),indent=2)+'\n',encoding='utf8')
    (run/'exit_code.txt').write_text('0\n',encoding='utf8')
    print(json.dumps(summary))


if __name__=='__main__':main()
