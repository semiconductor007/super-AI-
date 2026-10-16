"""Same-heat and behavior checks for v006's original-QC early exit; no GT."""
import argparse,hashlib,importlib,json,sys,types
sys.dont_write_bytecode=True
from pathlib import Path
from datetime import datetime,timezone,timedelta
from unittest.mock import patch

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_bytes((json.dumps(v,indent=2)+'\n').encode())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()

ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--dependencies',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
e=a.workspace/'experiments/20261016_gap_speed';v=e/'versions/v001';r=e/'runs'/a.run_id;r.mkdir(parents=True,exist_ok=False);state=dict(status='running',started_at=now());dump(r/'run_status.json',state)
try:
 sys.path.insert(0,str(a.dependencies));pkg=types.ModuleType('check_decode_v006');pkg.__path__=[str(v/'participant/pingpang/participant/z_auto_v001')];sys.modules[pkg.__name__]=pkg
 models=importlib.import_module(pkg.__name__+'.models');ref=importlib.import_module(pkg.__name__+'.reference_decode')
 import numpy as np,torch,cv2
 torch.set_num_threads(4);cv2.setNumThreads(1);decode=models.decode_function();checks=[]
 def check(name,heat,forced_failure=False):
  calls=[]
  original=decode.__globals__['minimize']
  def fit(*args,**kwargs):
   calls.append(1)
   if forced_failure:return types.SimpleNamespace(success=False)
   return original(*args,**kwargs)
  with patch.dict(decode.__globals__,minimize=fit):
   gold=decode(heat,1920,1080)[0];expected=ref.quality(gold[:,:2],(heat.flatten(2).amax(2)[0].numpy()>=.1),1920,1080);calls.clear();actual=ref.decode_reference(heat,decode,1920,1080)
  assert actual['geometry']==expected,name
  ids=actual['decode']['decoded_point_ids'];assert np.array_equal(np.array([actual['keypoints_xy'][i] for i in ids]),gold[ids,:2]),name
  assert actual['visibility']==(heat.flatten(2).amax(2)[0].numpy()>=.1).astype(int).tolist()
  assert all(actual['keypoints_xy'][i] is None for i in actual['decode']['skipped_point_ids'])
  assert len(calls)==len(ids)
  if expected['usable']:assert len(ids)==13
  # Exercise the actual TableModel integration using the same fixed heat.
  table=models.TableModel.__new__(models.TableModel);table.decode=decode;table._heat=lambda rgb:heat
  with patch.dict(decode.__globals__,minimize=fit):assert table.infer_reference(np.zeros((1080,1920,3),np.uint8))==actual
  json.dumps(actual,allow_nan=False)
  checks.append(dict(case=name,quality=expected['reason'],usable=expected['usable'],decoded_points=len(ids),coordinates_exact=True))
 audit=read(a.workspace/'experiments/20261015_z_auto_trial/analysis/remaining_cost_audit_v001.json')
 for x in audit['cpu_samples']:
  p=a.workspace/'experiments/20261015_z_auto_trial/runs/remaining_cost_audit_v001'/(x['video_id']+'_heat.npy');assert sha(p)==x['heat_sha256'];check(x['video_id']+'_real_heat',torch.from_numpy(np.load(p)))
 # All thirteen peaks at a border, exact ties, low confidence, and fit fallback.
 h=torch.zeros((1,13,9,12));h[:,:,0,0]=1;check('border_peaks',h)
 h=torch.zeros((1,13,9,12));h[:,:,3,4:6]=1;check('equal_maxima',h);check('optimizer_failure_ties',h,True)
 check('below_threshold',torch.zeros((1,13,9,12)));h=torch.zeros((1,13,9,12));h[:,:,3,4]=.1;check('exact_peak_threshold',h)
 # A synthetic valid plane, independent of any video or label.
 plane=importlib.import_module(pkg.__name__+'.quality').plane;xy=np.c_[960+180*plane[:,0]+50*plane[:,1],520+60*plane[:,0]-90*plane[:,1]]
 yy,xx=np.mgrid[:80,:140];heat=[]
 for x,y in xy:
  hx=(x+.5)*140/1920-.5;hy=(y+.5)*80/1080-.5;heat.append(np.exp(-((xx-hx)**2+(yy-hy)**2)/(2*1.2**2)))
 check('synthetic_valid_plane',torch.tensor(np.array(heat)[None],dtype=torch.float32))
 # QC boundary equivalence with exact coordinate decoder, independent of fit.
 from scipy.optimize import minimize
 for dx in [9.999999,10.,10.000001]:
  points=xy.copy();points[2,0]+=dx;heat=torch.zeros((1,13,2,14))
  for i in range(13):heat[0,i,0,i]=1
  def exact_decode(channels,width,height):
   ids=channels.flatten(2).argmax(2)[0].numpy();out=np.ones((1,len(ids),3));out[0,:,:2]=points[ids];return out
  actual=ref.decode_reference(heat,exact_decode,1920,1080);expected=ref.quality(points,np.ones(13,bool),1920,1080);assert actual['geometry']==expected
  checks.append(dict(case='QC_residual_'+str(dx),quality_exact=True,usable=expected['usable']))
 for value in [float('nan'),float('inf'),-float('inf')]:
  h=torch.zeros((1,13,3,4));h[0,12,2,3]=value
  try:ref.decode_reference(h,decode,1920,1080)
  except AssertionError:pass
  else:raise AssertionError('Nonfinite heat was silently accepted')
  checks.append(dict(case='nonfinite_'+str(value),original_finite_error_retained=True))
 result=dict(status='ok',model_forwards=0,GT_read=False,checks=checks,runtime_sources={p.name:sha(p) for p in (v/'participant/pingpang/participant/z_auto_v001').glob('*.py')});dump(r/'result.json',result);dump(e/'analysis'/f'{a.run_id}.json',result);state.update(status='ok',exit_code=0,finished_at=now());print(json.dumps(result))
except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
finally:dump(r/'run_status.json',state);(r/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())
