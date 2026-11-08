"""Render anonymous trajectory and RGB sheets. Precise XY labels never loaded."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = 'C:/Windows/Fonts/arial.ttf'
def font(size):
    return ImageFont.truetype(FONT_PATH,size)

def title(draw, text, pos=(24,16), size=26):
    draw.text(pos,text,font=font(size),fill='#172838')

def chart(draw, bounds, points, xlim, ylim, xlabel, ylabel, *, zero=True):
    left, top, right, bottom = bounds
    def pos(x,y):
        return (left+(x-xlim[0])/(xlim[1]-xlim[0])*(right-left),
                bottom-(y-ylim[0])/(ylim[1]-ylim[0])*(bottom-top))
    draw.rectangle(bounds,fill='#fafcfe',outline='#9aabb9',width=2)
    for i in range(5):
        x=xlim[0]+i*(xlim[1]-xlim[0])/4
        px=pos(x,ylim[0])[0]
        draw.line((px,top,px,bottom),fill='#dce3e9')
        draw.text((px-22,bottom+8),f'{x:.2f}',font=font(16),fill='#405464')
        y=ylim[0]+i*(ylim[1]-ylim[0])/4
        py=pos(xlim[0],y)[1]
        draw.line((left,py,right,py),fill='#dce3e9')
        draw.text((left-68,py-10),f'{y:.3f}',font=font(16),fill='#405464')
    if zero and xlim[0] <= 0 <= xlim[1]:
        px=pos(0,ylim[0])[0]
        draw.line((px,top,px,bottom),fill='#24303a',width=2)
    for a,b in zip(points,points[1:]):
        if b[3] == a[3]+1 and a[1] is not None and b[1] is not None:
            draw.line((*pos(a[0],a[1]),*pos(b[0],b[1])),fill='#6c92b2',width=2)
    for x,y,c,fid in points:
        if y is None:
            px,py=pos(x,ylim[0])
            draw.line((px-4,py-4,px+4,py+4),fill='#bd3545',width=2)
            draw.line((px-4,py+4,px+4,py-4),fill='#bd3545',width=2)
            continue
        px,py=pos(x,y)
        color='#246b9e' if c>=.75 else '#d99120'
        draw.ellipse((px-4,py-4,px+4,py+4),fill=color)
    title(draw,xlabel,((left+right)/2-130,bottom+32),18)
    title(draw,ylabel,(left,top-28),20)

def padded(values):
    if not values:return (0,1)
    lo,hi=min(values),max(values)
    margin=max(.015,(hi-lo)*.12)
    return (lo-margin,hi+margin)

def trajectory(sample,path):
    image=Image.new('RGB',(1400,1200),'white')
    draw=ImageDraw.Draw(image)
    title(draw,sample['review_id']+' | TRAJECTORY ONLY')
    title(draw,'t=0 is a review reference, not a ground-truth event. Real relative timestamps.',(24,55),21)
    title(draw,'Blue: detection confidence >=0.75. Amber: weaker observation. Red x: no detection.',(24,88),19)
    rows=sample['observations']
    def points(field,denom):
        return [(r['native_pts_seconds']-sample['center_seconds'],
                 r['detection'][field]/denom if r['detection'] else None,
                 r['detection']['conf'] if r['detection'] else 0,r['native_frame']) for r in rows]
    xp,yp=points('x',sample['width']),points('y',sample['height'])
    chart(draw,(100,165,1330,445),xp,(-.4,.4),padded([p[1] for p in xp if p[1] is not None]),
          'Time relative to center (s)','Image x / width')
    chart(draw,(100,550,1330,830),yp,(-.4,.4),padded([p[1] for p in yp if p[1] is not None]),
          'Time relative to center (s)','Image y / height (larger = lower on screen)')
    cp=[(r['native_pts_seconds']-sample['center_seconds'],r['detection']['conf'] if r['detection'] else None,
         r['detection']['conf'] if r['detection'] else 0,r['native_frame']) for r in rows]
    chart(draw,(100,935,1330,1090),cp,(-.4,.4),(0,1),'Time relative to center (s)','Detector confidence; not event probability')
    path.parent.mkdir(parents=True,exist_ok=True)
    image.save(path)

def sheet(sample,frames,root,local=False):
    cell_w=480 if not local else 400
    image_h=270 if not local else max(r['xyxy'][3]-r['xyxy'][1] for r in sample['roi'])
    cell_h=image_h+36
    rows=math.ceil(len(frames)/3)
    image=Image.new('RGB',(cell_w*3,110+rows*cell_h),'#ffffff')
    draw=ImageDraw.Draw(image)
    title(draw,sample['review_id']+(' | LOCAL RGB' if local else ' | FULL-SCENE RGB'))
    title(draw,'Relative time to t=0. No GT/decision overlay. Judge the event near the center.',(20,52),20)
    for index,(receipt,roi,rel) in enumerate(zip(frames,sample['roi'],sample['relative_seconds'])):
        src=Image.open(root/receipt['path']).convert('RGB')
        assert hashlib.sha256(src.tobytes()).hexdigest()==receipt['rgb24_sha256']
        if local:
            src=src.crop(tuple(roi['xyxy']))
            target=root/'rgb'/sample['review_id']/'local'/Path(receipt['path']).name
            target.parent.mkdir(parents=True,exist_ok=True)
            src.save(target)
        else:
            src.thumbnail((cell_w,270),Image.Resampling.LANCZOS)
        left=(index%3)*cell_w
        top=110+(index//3)*cell_h
        center=abs(rel)<1e-8
        draw.rectangle((left,top,left+cell_w-1,top+cell_h-1),outline='#bcc7d0',width=1)
        draw.rectangle((left,top,left+cell_w,top+30),fill='#e0e7ed' if center else '#f4f6f8')
        title(draw,f'{rel:+.3f} s'+('  |  t=0' if center else ''),(left+12,top+3),20)
        image.paste(src,(left+(cell_w-src.width)//2,top+34+(image_h-src.height)//2))
    target=root/'rgb'/f"{sample['review_id']}_{'local' if local else 'scene'}.png"
    image.save(target)
    return target

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,required=True)
    args=parser.parse_args()
    started=time.perf_counter()
    plan=json.loads((args.run/'secret/render_plan.json').read_text(encoding='utf-8'))
    decoded=json.loads((args.run/'secret/decode_receipt.json').read_text(encoding='utf-8'))
    outputs=[]
    for sample in plan:
        path=args.run/'trajectory'/f"{sample['review_id']}.png"
        trajectory(sample,path)
        outputs.append(path)
        frames=[r for r in decoded['frames'] if r['review_id']==sample['review_id']]
        frames.sort(key=lambda r:r['frame_id'])
        assert [r['frame_id'] for r in frames]==sample['frame_ids']
        outputs.append(sheet(sample,frames,args.run))
        outputs.append(sheet(sample,frames,args.run,local=True))
    receipt=dict(schema='pilot_render.v1',wall_seconds=time.perf_counter()-started,
        sheets=len(outputs),cases=len(plan),raw_frames=len(decoded['frames']),
        raw_rgb_identity_verified=True,gt_xy_used=False,model_forwards=0,training=0,ssh=0,
        protected33_used=False,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        files=[dict(path=str(p.relative_to(args.run)),sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                    bytes=p.stat().st_size) for p in outputs])
    with (args.run/'render_receipt.json').open('x',encoding='utf-8') as f:
        json.dump(receipt,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print(json.dumps({k:receipt[k] for k in ['wall_seconds','sheets','cases','raw_frames','raw_rgb_identity_verified']}))

if __name__=='__main__':
    main()
