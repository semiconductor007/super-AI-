"""Participant-local loaders; no torch.hub, training imports or network access."""
import ast,hashlib,importlib.util,json,sys,types
from pathlib import Path
import cv2,numpy as np,torch
from scipy.optimize import minimize
from .quality import quality
from .backend_compat import install
ROOT=Path(__file__).resolve().parent
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dependencies():
 cfg=json.loads((ROOT/'config.json').read_text());archive=ROOT/'runtime_dependencies.zip'
 if digest(archive)!=cfg['dependencies_sha256']:raise ValueError('Runtime dependency archive mismatch')
 for p in [archive,ROOT/'vendor']:
  if str(p) not in sys.path:sys.path.insert(0,str(p))
def decode_function():
 p=ROOT/'vendor/table_source/tabledetection/helper_tabledetection.py';node=next(x for x in ast.parse(p.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='extract_position_torch_gaussian')
 scope=dict(np=np,torch=torch,F=torch.nn.functional,minimize=minimize,THRESHOLD=.1,KEYPOINT_VISIBLE=1,KEYPOINT_INVISIBLE=0)
 exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),scope);return scope[node.name]
class TableModel:
 def __init__(self,device):
  dependencies();from segformer_plusplus.build_model import create_model
  self.device=torch.device(device);p=ROOT.parent/'weights/z_auto/table_keypoints_b2.pt'
  if digest(p)!='160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df':raise ValueError('Table checkpoint mismatch')
  ck=torch.load(p,map_location='cpu',weights_only=True);self.resolution=ck['additional_info']['image_resolution']
  class Topology(torch.nn.Module):
   def __init__(self):super().__init__();self.model=create_model(backbone='b2',tome_strategy='bsm_hq',out_channels=13,pretrained=False)
   def forward(self,x):return self.model(x)
  self.model=Topology();self.model.load_state_dict(ck['model_state_dict'],strict=True);self.model.to(self.device).eval();self.decode=decode_function()
 @torch.inference_mode()
 def _heat(self,rgb):
  h,w=rgb.shape[:2];x=(cv2.resize(rgb,self.resolution)/255.-[.485,.456,.406])/[.229,.224,.225];x=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None].to(self.device)
  return self.model(x).cpu()
 @torch.inference_mode()
 def infer(self,rgb):
  h,w=rgb.shape[:2];heat=self._heat(rgb);assert torch.isfinite(heat).all();raw=self.decode(heat,w,h)[0];peak=heat.flatten(2).amax(2)[0].numpy();return raw[:,:2],peak>=.1,peak
 @torch.inference_mode()
 def infer_reference(self,rgb):
  from .reference_decode import decode_reference
  h,w=rgb.shape[:2];return decode_reference(self._heat(rgb),self.decode,w,h)
class ZModel:
 def __init__(self,device,batch_size=16):
  dependencies();self.device=torch.device(device);self.batch_size=batch_size;source=ROOT/'vendor/uplifting_source';scope={'np':np};wanted={'HEIGHT','WIDTH','MAX_FPS','TABLE_HEIGHT','TABLE_LENGTH','TABLE_WIDTH','table_points','KEYPOINT_VISIBLE','KEYPOINT_INVISIBLE'}
  for p in [source/'tabledetection/helper_tabledetection.py',source/'uplifting/helper.py']:
   for n in ast.parse(p.read_text()).body:
    if isinstance(n,ast.Assign):
     names={x.id for target in n.targets for x in ast.walk(target) if isinstance(x,ast.Name)}
     if names and names<=wanted:exec(compile(ast.Module(body=[n],type_ignores=[]),str(p),'exec'),scope)
  helper=types.ModuleType('uplifting.helper')
  for k in wanted:setattr(helper,k,scope[k])
  sys.modules['uplifting.helper']=helper;p=source/'uplifting/model.py';spec=importlib.util.spec_from_file_location('participant_frozen_uplifting',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
  weight=ROOT.parent/'weights/z_auto/uplifting_ours.pt'
  if digest(weight)!='fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77':raise ValueError('Z checkpoint mismatch')
  ck=torch.load(weight,map_location='cpu',weights_only=True);i=ck['additional_info'];self.model=m.get_model(name=i['name'],size=i['size'],mode=i['tabletoken_mode'],time_rotation=i['time_rotation']);self.model.load_state_dict(ck['model_state_dict'],strict=True);install(m,torch);self.model.to(self.device).eval()
 @torch.inference_mode()
 def predict(self,windows,table_xy,visibility,width,height):
  output=[]
  for start in range(0,len(windows),self.batch_size):
   batch=windows[start:start+self.batch_size];size=max(50,max(len(w['xy'])+1 for w in batch));b=len(batch);ball=np.zeros((b,size,2),np.float32);times=np.zeros((b,size),np.float32);mask=np.zeros((b,size),np.float32);tb=np.ones((b,13,3),np.float32)
   for j,w in enumerate(batch):
    n=len(w['xy']);ball[j,:n]=np.asarray(w['xy'])/[width,height];times[j,:n]=np.asarray(w['times'])-w['times'][0];mask[j,:n]=1;tb[j,:,:2]=np.asarray(table_xy)/[width,height];tb[j,:,2]=visibility
   spin,pos=self.model(*(torch.from_numpy(x).to(self.device) for x in [ball,tb,mask,times]));values=pos.cpu().numpy()
   if not np.isfinite(values).all():raise ValueError('Non-finite z model output')
   for j,w in enumerate(batch):
    xyz=values[j,:len(w['xy'])];output.append(np.stack([.7625-xyz[:,1],xyz[:,0]+1.37,xyz[:,2]-.76],axis=-1))
  return output
