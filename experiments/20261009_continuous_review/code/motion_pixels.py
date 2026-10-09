"""Mechanical moving-light-pixel aid for manual native-frame inspection.

No candidate model, saved prediction, publisher label, event classifier or
parameter optimization is read. Components are NOT ground truth or events.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from extract_review import ROOT,EXP,frames,sha


def components(mask):
    ys,xs=np.nonzero(mask)
    points=set(zip(xs.tolist(),ys.tolist()))
    result=[]
    while points:
        x,y=points.pop();todo=[(x,y)];part=[]
        while todo:
            x,y=todo.pop();part.append((x,y))
            for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(-1,1),(1,-1)):
                q=x+dx,y+dy
                if q in points:points.remove(q);todo.append(q)
        if 4<=len(part)<=180:
            xx,yy=zip(*part);width=max(xx)-min(xx)+1;height=max(yy)-min(yy)+1
            if width<=35 and height<=20:
                result.append(dict(x=sum(xx)/len(xx),y=sum(yy)/len(yy),area=len(part),width=width,height=height))
    return result


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--test',type=int,required=True)
    ap.add_argument('--start',type=int,required=True);ap.add_argument('--end',type=int,required=True)
    ap.add_argument('--crop',type=int,nargs=4,required=True);a=ap.parse_args()
    path=ROOT/f'datasets/openttgames/test_{a.test}/test_{a.test}.mp4'
    dest=EXP/f'runs/review_v1/test{a.test}_light_pixels_v2.json'
    if dest.exists():raise FileExistsError(dest)
    previous=None;rows=[]
    for fid,image in frames(path,list(range(a.start-1,a.end+1)),120):
        rgb=np.asarray(image.crop(a.crop)).astype(np.int16);r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
        if previous is not None:
            moving=np.max(np.abs(rgb-previous),axis=2)>12
            light=(r>45)&(g>45)&(b>45)&(b>=r*.93)&(g>=r*.8)&(b<g*1.8)
            dots=components(moving&light)
            for dot in dots:dot['x']+=a.crop[0];dot['y']+=a.crop[1]
            rows.append(dict(native_frame=fid,components=dots))
        previous=rgb
    with dest.open('xb') as f:f.write((json.dumps(dict(status='inspection_aid_not_labels',
        candidate_predictions_read=False,publisher_labels_read=False,events=[],
        media_sha256=sha(path),helper_sha256=sha(Path(__file__)),crop=a.crop,rows=rows),indent=2)+'\n').encode())
    print(json.dumps(dict(path=str(dest),frames=len(rows),components=sum(len(r['components']) for r in rows))))


if __name__=='__main__':main()
