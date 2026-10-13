"""Fixed training-image diagnostic; not a runtime variant or public tuning."""
import ast
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime,timezone,timedelta

exp=Path(__file__).resolve().parents[1];task=exp/'versions/v003/participant/pingpang';sys.path.insert(0,str(task))
ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,default=exp/'analysis/net_gate_diagnostic.json');args=ap.parse_args()
import cv2
import numpy as np
from PIL import Image
from participant.e06_v003 import surface

cfg=json.loads((task/'participant/e06_v003/config.json').read_text(encoding='utf8'));tree=ast.parse((task/'participant/e06_v003/surface.py').read_text(encoding='utf8'))
fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='from_probability')
matched=[n for n in fn.body if isinstance(n,ast.If) and ast.unparse(n.test)=='net is None']
assert len(matched)==1
fn.body=[n for n in fn.body if n is not matched[0]]
ns=dict(surface.__dict__);exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'<net gate ablation diagnostic>','exec'),ns)
alternate=ns['from_probability'];root=Path('D:/mCloudDownload');old=root/'experiments/20261013_e06_segmentation_probe'
selection=json.loads((root/'experiments/20261013_e06_v002_trial/analysis/training_selection.json').read_text(encoding='utf8'))
images=[(p['video_id'],np.asarray(Image.open(p['local_frame']).convert('RGB'))) for p in selection]
cap=cv2.VideoCapture(str(root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4'))
for f in range(13):ok,bgr=cap.read()
cap.release();assert ok;images.append(('external_half_scene_f12',cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)))
rows=[]
for name,rgb in images:
 prob=np.load(old/'runs/fixed_images_v3/author_uint8'/(name+'_probability.npy'))
 r=alternate(rgb,prob,0,cfg);row=dict(image_id=name,state=r['state'],reason=r['reason'],region=r['region'],half_challenges=[])
 ys,xs=np.nonzero(prob>.8)
 for axis,v in [('x',xs),('y',ys)]:
  mid=int(np.median(v));p=prob.copy()
  if axis=='x':p[:,mid:]=0
  else:p[mid:,:]=0
  q=alternate(rgb,p,0,cfg);row['half_challenges'].append(dict(axis=axis,state=q['state'],reason=q['reason'],region=q['region']))
 rows.append(row)
out=args.output;out.parent.mkdir(parents=True,exist_ok=True)
summary=dict(scope='fixed training-image net-gate diagnostic, no runtime changes',started_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
 usable=sum(p['state']=='usable' for p in rows),half_usable=[dict(image_id=p['image_id'],**q) for p in rows for q in p['half_challenges'] if q['state']=='usable'],
 rows=rows,contact_GT_used=False,server_access=False)
with out.open('x',encoding='utf8') as f:f.write(json.dumps(summary,indent=2)+'\n')
print(json.dumps({k:summary[k] for k in ('usable','half_usable')}))
