"""Fixed-source model probe with exact author decoding and explicit geometry QC."""
import argparse,ast,hashlib,json,sys,time,traceback
from pathlib import Path
from datetime import datetime,timezone,timedelta
E=Path(__file__).resolve().parents[1]
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--dependencies',type=Path,required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--public',action='store_true');ap.add_argument('--resume-from',type=Path);a=ap.parse_args()
 completed=set()
 if a.resume_from:
  if not a.public:ap.error('--resume-from requires --public')
  pause=read(E/'analysis/pause_receipt.json')
  for name,digest in pause['records'].items():
   path=a.resume_from/name
   assert sha(path)==digest,name
   record=read(path);assert name==record['image_id']+'.json'
   completed.add(record['image_id'])
  assert len(completed)==pause['completed_reference_images']==55
 run=E/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
 state=dict(status='running',started_at=now(),exit_code=None,images_forwarded=0,training_runs=0,server_access=False,event_GT_read=False,full_inference_FPS=None,resume_from=str(a.resume_from) if a.resume_from else None,completed_inputs_preserved=len(completed));dump(run/'run_status.json',state)
 try:
  import socket
  sys.path.insert(0,str(a.dependencies))
  import torch,numpy as np,cv2
  from scipy.optimize import minimize
  from PIL import Image,ImageDraw
  assert torch.__version__=='2.1.2+cpu' and np.__version__=='1.26.4'
  cfg=read(E/'protocol.json');weight=E/'weights/table_keypoints_b2.pt';assert sha(weight)==cfg['checkpoint_sha256']
  receipt=read(E/'analysis/source_receipt.json')
  for p in receipt['files']:
   root='segformerpp' if p['repo']=='KieDani/SegformerPlusPlus' else 'uplifting'
   assert sha(E/'sources'/root/p['path'])==p['sha256']
  # Block unexpected network calls during model construction and inference.
  socket.create_connection=lambda *args,**kwargs:(_ for _ in ()).throw(RuntimeError('network prohibited in probe'))
  sys.path.insert(0,str(E/'sources/segformerpp/model_without_OpenMMLab'))
  from segformer_plusplus.build_model import create_model
  torch.set_num_threads(4);torch.manual_seed(20261014)
  checkpoint=torch.load(weight,map_location='cpu',weights_only=True);info=checkpoint['additional_info']
  assert info['model_name']=='segformerpp_b2' and list(info['image_resolution'])==cfg['input_size_from_checkpoint']
  class Topology(torch.nn.Module):
   def __init__(self):
    super().__init__();self.model=create_model(backbone='b2',tome_strategy='bsm_hq',out_channels=13,pretrained=False)
   def forward(self,x):return self.model(x)
  model=Topology();model.load_state_dict(checkpoint['model_state_dict'],strict=True);model.eval()
  hp=E/'sources/uplifting/tabledetection/helper_tabledetection.py';tree=ast.parse(hp.read_text(encoding='utf-8'))
  node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='extract_position_torch_gaussian')
  scope=dict(np=np,torch=torch,F=torch.nn.functional,minimize=minimize,THRESHOLD=.1,KEYPOINT_VISIBLE=1,KEYPOINT_INVISIBLE=0)
  exec(compile(ast.Module(body=[node],type_ignores=[]),str(hp),'exec'),scope);decode=scope[node.name]
  # A real upstream failure path: flat below-threshold heatmaps return visible=1.
  raw_zero=decode(torch.zeros((1,13,4,4)),1920,1080)
  decoder_contract=dict(upstream_zero_visible=int(raw_zero[0,:,2].sum()),intended_zero_visible=0,override_mask_from_raw_peak=True)
  assert decoder_contract['upstream_zero_visible']==13
  tp=E/'sources/uplifting/tabledetection/transforms.py';nodes=ast.parse(tp.read_text(encoding='utf-8')).body
  required={'Resize','NormalizeImage','Compose','get_transform'};selected=[n for n in nodes if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in required]
  transforms=dict(np=np,cv2=cv2,torch=torch);exec(compile(ast.Module(body=selected,type_ignores=[]),str(tp),'exec'),transforms)
  transform=transforms['get_transform']('test',info['image_resolution'])
  manifest=read(a.workspace/'experiments/z坐标相关处理汇总-张恒涛10.14/reproduce/height/manifest.json')['videos'];inputs=[]
  if a.public:
   vids=read(a.workspace/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json');paths={v['video_id']:v for v in vids}
   for m in manifest:
    requests=[m['n_frames']//2,m['n_frames']//4,3*m['n_frames']//4,0,m['n_frames']-1]
    pending=[f for f in requests if m['video_id']+f'_f{f:04d}' not in completed]
    if not pending:continue
    video=Path(paths[m['video_id']]['path']);assert sha(video)==paths[m['video_id']]['actual_sha256'];cap=cv2.VideoCapture(str(video));images={};idx=0
    while True:
     ok,bgr=cap.read()
     if not ok:break
     if idx in pending:images[idx]=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
     idx+=1
    cap.release();assert idx==m['n_frames'] and set(images)==set(pending)
    for j,f in enumerate(requests):
     if f in pending:inputs.append((m['video_id']+f'_f{f:04d}',images[f],dict(video_id=m['video_id'],frame_id=f,reference_order=j,input_path=str(video),input_sha256=sha(video))))
   if a.resume_from:assert len(inputs)==20
  else:
   selection=read(a.workspace/'experiments/20261013_e06_v002_trial/analysis/training_selection.json');prior=read(a.workspace/'experiments/20261013_e06_v002_trial/runs/train_geometry_v1/geometry_results.json');hashes={p['input_path']:p['input_sha256'] for p in prior['cases']}
   for p in selection:
    path=Path(p['local_frame']);assert sha(path)==hashes[str(path)];inputs.append((p['video_id'],np.asarray(Image.open(path).convert('RGB')),dict(input_path=str(path),input_sha256=sha(path))))
   video=a.workspace/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4';cap=cv2.VideoCapture(str(video))
   for f in range(13):ok,bgr=cap.read()
   cap.release();assert ok;inputs.append(('external_half_scene_f12',cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),dict(input_path=str(video),input_sha256=sha(video),frame_id=12)))
  plane=np.array([[-1.37,.7625],[-1.37,-.7625],[0,.7625],[0,-.7625],[1.37,.7625],[1.37,-.7625],[0,.915],[0,-.915],[0,0],[-1,-1],[-1,-1],[-1.37,0],[1.37,0]],float)
  def geometry(points,visible,w,h):
   corners=[0,1,4,5];order=[0,1,5,4]
   if not all(visible[i] and 0<=points[i,0]<w and 0<=points[i,1]<h for i in corners):return dict(usable=False,reason='four_confident_in_image_corners_unavailable')
   quad=points[order].astype(np.float32)
   if not cv2.isContourConvex(quad) or abs(cv2.contourArea(quad))<1:return dict(usable=False,reason='degenerate_or_crossed_corners')
   extra=[i for i in [2,3,6,7,8,11,12] if visible[i] and 0<=points[i,0]<w and 0<=points[i,1]<h]
   if len(extra)<3:return dict(usable=False,reason='extra_planar_support_unavailable')
   H=cv2.getPerspectiveTransform(plane[corners].astype(np.float32),points[corners].astype(np.float32));world=np.c_[plane[extra],np.ones(len(extra))]@H.T
   if np.any(abs(world[:,2])<1e-8):return dict(usable=False,reason='invalid_plane_projection')
   errors=np.linalg.norm(world[:,:2]/world[:,2:]-points[extra],axis=1);limit=10*h/1080
   good=bool(float(errors.max())<=limit)
   return dict(usable=good,reason='geometry_supported_not_calibrated' if good else 'extra_planar_disagreement',extra_ids=extra,extra_residuals_px=errors.tolist(),limit_px=limit,H_plane_to_image=H.tolist())
  results=[];cards=[]
  for name,rgb,source in inputs:
   h,w=rgb.shape[:2];prepared=transform({'image':rgb.copy()})['image'];tensor=torch.from_numpy(np.ascontiguousarray(prepared.transpose(2,0,1))).float()[None]
   start=time.perf_counter()
   with torch.inference_mode():heat=model(tensor)
   seconds=time.perf_counter()-start;state['images_forwarded']+=1
   assert heat.ndim==4 and heat.shape[1]==13 and torch.isfinite(heat).all()
   raw=decode(heat,w,h)[0];peaks=heat.flatten(2).amax(2)[0].numpy();visible=peaks>=.1;qc=geometry(raw[:,:2],visible,w,h)
   rec=dict(image_id=name,source=source,width=w,height=h,keypoints_xy=raw[:,:2].tolist(),raw_upstream_visibility=raw[:,2].tolist(),raw_peak=peaks.tolist(),visibility=visible.astype(int).tolist(),geometry=qc,forward_seconds=seconds)
   dump(run/(name+'.json'),rec);results.append(rec)
   im=Image.fromarray(rgb);draw=ImageDraw.Draw(im);scale=h/1080
   for i,(x,y) in enumerate(raw[:,:2]):
    if not visible[i]:continue
    color='#00ee99' if i in [0,1,4,5] else '#ffaa22';r=max(3,5*scale);draw.ellipse((x-r,y-r,x+r,y+r),outline=color,width=2);draw.text((x+6,y-14),str(i),fill=color)
   if all(visible[i] for i in [0,1,4,5]):draw.line([tuple(raw[i,:2]) for i in [0,1,5,4,0]],fill='#ff44dd',width=2)
   im.thumbnail((640,360));card=Image.new('RGB',(640,392),'#202020');card.paste(im,(0,32));ImageDraw.Draw(card).text((8,8),name+' '+qc['reason'],fill='white');card.save(run/(name+'_overlay.jpg'));cards.append(card)
   print(json.dumps(dict(image=name,visible=int(visible.sum()),quality=qc,seconds=seconds)),flush=True);dump(run/'run_status.json',state)
  from collections import Counter
  summary=dict(checked_at=now(),strict_load_success=True,torch=torch.__version__,numpy=np.__version__,checkpoint_sha256=sha(weight),checkpoint_metadata=info,parameters=sum(p.numel() for p in model.parameters()),weight_tensors=len(checkpoint['model_state_dict']),decoder_contract=decoder_contract,protocol_sha256=sha(E/'protocol.json'),script_sha256=sha(Path(__file__)),case_count=len(results),geometry_counts=dict(Counter(p['geometry']['reason'] for p in results)),usable=sum(p['geometry']['usable'] for p in results),cases=results,training_runs=0,event_scoring=False,full_inference_FPS=None)
  dump(run/'summary.json',summary)
  for start in range(0,len(cards),15):
   page=cards[start:start+15];grid=Image.new('RGB',(1920,392*((len(page)+2)//3)),'#202020')
   for j,card in enumerate(page):grid.paste(card,(j%3*640,j//3*392))
   grid.save(run/f'overview_{start//15:02d}.jpg')
  state.update(status='ok',finished_at=now(),exit_code=0,usable=summary['usable'])
 except BaseException as ex:state.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(ex).__name__}: {ex}');traceback.print_exc();raise
 finally:dump(run/'run_status.json',state);(run/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
if __name__=='__main__':main()
