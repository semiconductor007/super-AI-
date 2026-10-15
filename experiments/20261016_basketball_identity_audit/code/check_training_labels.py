"""Overlay eight pre-existing train-only audit samples before detector fine-tuning."""
import argparse, collections, json, pathlib
from PIL import Image,ImageDraw,ImageFont

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    samples=json.loads((a.original/'audit_samples.json').read_text(encoding='utf-8'))
    selected=[5,0,2,10,14,15,16,23]; gt=collections.defaultdict(list)
    for s in (a.input/'gt.jsonl').read_text(encoding='utf-8').splitlines():
        r=json.loads(s); gt[r['video_id'],r['frame_id']].append(r)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',17); result=[]
    for page,indices in enumerate([selected[:4],selected[4:]],1):
        canvas=Image.new('RGB',(1280,800),'white'); draw=ImageDraw.Draw(canvas)
        for j,i in enumerate(indices):
            s=samples[i]; im=Image.open(s['path']).convert('RGB'); d=ImageDraw.Draw(im)
            for r in gt[s['video_id'],s['frame_id']]:
                box=[x/3 for x in r['bbox']]; d.rectangle(box,outline=(0,255,80),width=2); d.text((box[0],max(0,box[1]-18)),str(r['track_id']),font=font,fill=(0,255,80))
            x=j%2*640; y=j//2*400; canvas.paste(im,(x,y+40))
            draw.text((x+5,y+5),f'#{i} {s["video_id"]} f{s["frame_id"]} GT={s["GT_boxes"]}',fill='black',font=font)
            result.append({'index':i,'video_id':s['video_id'],'frame_id':s['frame_id'],'GT_boxes':s['GT_boxes']})
        canvas.save(a.output/f'train_GT_{page}.jpg',quality=94)
    (a.output/'samples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['input','original','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
