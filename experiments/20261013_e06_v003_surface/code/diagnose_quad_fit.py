"""Development diagnostic only: enclosing four supporting lines, net gate kept."""
import ast
import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from PIL import Image

exp=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=exp/'analysis/quad_fit_diagnostic.json');args=ap.parse_args()
task=exp/'versions/v003/participant/pingpang'
sys.path.insert(0,str(task))
from participant.e06_v003 import surface


def enclosing_quad(hull):
    original=hull.reshape(-1,2).astype(float)
    p=original.copy()
    while len(p)>4:
        previous=np.roll(p,1,axis=0);following=np.roll(p,-1,axis=0)
        v=p-previous;w=following-p
        areas=np.abs(v[:,0]*w[:,1]-v[:,1]*w[:,0])
        p=np.delete(p,int(np.argmin(areas)),axis=0)
    normals=[];offsets=[]
    center=p.mean(axis=0)
    for i in range(4):
        a,b=p[i],p[(i+1)%4];v=b-a
        n=np.array([-v[1],v[0]])/max(np.linalg.norm(v),1e-12)
        if (center-a)@n>0:n=-n
        normals.append(n);offsets.append(float((original@n).max()))
    q=[]
    for i in range(4):
        A=np.array([normals[(i-1)%4],normals[i]])
        if abs(np.linalg.det(A))<1e-6:return np.empty((0,1,2),np.float32)
        q.append(np.linalg.solve(A,[offsets[(i-1)%4],offsets[i]]))
    return np.array(q,dtype=np.float32).reshape(4,1,2)


cfg=json.loads((task/'participant/e06_v003/config.json').read_text(encoding='utf8'))
tree=ast.parse((task/'participant/e06_v003/surface.py').read_text(encoding='utf8'))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='from_probability')
assignment=next(n for n in fn.body if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='poly')
assignment.value=ast.parse('enclosing_quad(hull)',mode='eval').body
ns=dict(surface.__dict__,enclosing_quad=enclosing_quad)
exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'<quad fit diagnostic>','exec'),ns)
alternate=ns['from_probability'];root=Path('D:/mCloudDownload')
selection=json.loads((root/'experiments/20261013_e06_v002_trial/analysis/training_selection.json').read_text(encoding='utf8'))
images=[(p['video_id'],np.asarray(Image.open(p['local_frame']).convert('RGB'))) for p in selection]
cap=cv2.VideoCapture(str(root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4'))
for f in range(13):ok,bgr=cap.read()
cap.release();assert ok
images.append(('external_half_scene_f12',cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
rows=[]
for name,rgb in images:
    prob=np.load(root/'experiments/20261013_e06_segmentation_probe/runs/fixed_images_v3/author_uint8'/(name+'_probability.npy'))
    r=alternate(rgb,prob,0,cfg)
    row=dict(image_id=name,result=r,half_challenges=[])
    ys,xs=np.nonzero(prob>.8)
    for axis,v in [('x',xs),('y',ys)]:
        mid=int(np.median(v));p=prob.copy()
        if axis=='x':p[:,mid:]=0
        else:p[mid:,:]=0
        q=alternate(rgb,p,0,cfg)
        row['half_challenges'].append(dict(axis=axis,state=q['state'],reason=q['reason'],region=q['region']))
    rows.append(row)
summary=dict(scope='fixed-image enclosing-quad development diagnostic; net gate unchanged, runtime untouched',
    usable=sum(p['result']['state']=='usable' for p in rows),
    half_usable=[dict(image_id=p['image_id'],**q) for p in rows for q in p['half_challenges'] if q['state']=='usable'],
    rows=rows,contact_GT_used=False,server_access=False)
args.output.parent.mkdir(parents=True,exist_ok=True)
with args.output.open('x',encoding='utf8') as f:f.write(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in ('usable','half_usable')}))
print(json.dumps([(p['image_id'],p['result']['reason']) for p in rows]))
