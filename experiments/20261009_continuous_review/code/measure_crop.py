"""Print bright-pixel centroids in a manually supplied narrow crop.

Coordinate ruler only: no contact classification and no persisted labels.
The reader must verify that each measured component is the visible ball.
"""
import argparse
import json
import numpy as np
from extract_review import ROOT, frames


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--test',type=int,required=True)
    ap.add_argument('--start',type=int,required=True)
    ap.add_argument('--end',type=int,required=True)
    ap.add_argument('--crop',type=int,nargs=4,required=True)
    ap.add_argument('--min-r',type=int,default=90)
    ap.add_argument('--min-g',type=int,default=120)
    ap.add_argument('--min-b',type=int,default=100)
    a=ap.parse_args()
    path=ROOT/f'datasets/openttgames/test_{a.test}/test_{a.test}.mp4'
    for fid,im in frames(path,range(a.start,a.end+1),120):
        rgb=np.asarray(im.crop(a.crop)).astype(np.int16)
        r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
        ys,xs=np.nonzero((r>a.min_r)&(g>a.min_g)&(b>a.min_b))
        points=set(zip(xs.tolist(),ys.tolist()));dots=[]
        while points:
            pt=points.pop();todo=[pt];part=[]
            while todo:
                x,y=todo.pop();part.append((x,y))
                for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,-1),(-1,1),(1,-1)):
                    q=x+dx,y+dy
                    if q in points:points.remove(q);todo.append(q)
            if 10<=len(part)<=1000:
                xx,yy=zip(*part)
                dots.append(dict(x=round(sum(xx)/len(xx)+a.crop[0],2),
                    y=round(sum(yy)/len(yy)+a.crop[1],2),area=len(part),
                    w=max(xx)-min(xx)+1,h=max(yy)-min(yy)+1))
        print(json.dumps(dict(frame=fid,components=dots)))


if __name__=='__main__':main()
