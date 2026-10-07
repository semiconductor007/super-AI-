"""Local visual review sheets from the existing team packages."""
import argparse,json
from pathlib import Path
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3]
def package(letter):
    p=ROOT/'团队标注_20261003'/f'{letter}_标注包'
    return p,json.loads((p/'data.js').read_text(encoding='utf-8').split(' = ',1)[1].strip().rstrip(';'))
def sheet(letter,cid,a,b,out,crop=None):
    p,d=package(letter);c=next(c for c in d['clips'] if c['clip_id']==cid)
    ids=list(range(a,min(b+1,len(c['frames']))));cols=4;cw,ch=400,260
    canvas=Image.new('RGB',(cols*cw,((len(ids)+cols-1)//cols)*ch),'white');draw=ImageDraw.Draw(canvas)
    for j,i in enumerate(ids):
        f=c['frames'][i];im=Image.open(p/f['image']).convert('RGB')
        xy=f['ball_center']
        if xy:
            x,y=xy[0]*im.width/c['width'],xy[1]*im.height/c['height']
            ImageDraw.Draw(im).ellipse((x-5,y-5,x+5,y+5),outline='red',width=2)
        if crop:im=im.crop(crop)
        im.thumbnail((cw,ch-22));x=(j%cols)*cw;y=(j//cols)*ch
        canvas.paste(im,(x,y));draw.text((x+3,y+ch-20),f'{cid} / {i} / {f["timestamp"]:.4f}s',fill='black')
    out.parent.mkdir(parents=True,exist_ok=True);canvas.save(out,quality=92)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('letter');a.add_argument('cid');a.add_argument('start',type=int);a.add_argument('end',type=int);a.add_argument('output',type=Path);a.add_argument('--crop',nargs=4,type=int)
    v=a.parse_args();sheet(v.letter,v.cid,v.start,v.end,v.output,v.crop)
