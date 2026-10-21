"""Source localization on a fixed three-frame public sample, not model selection."""
import hashlib,json,subprocess,sys
from pathlib import Path
import numpy as np
import torch,cv2
ROOT=Path('/mnt/storage/experiments/20261021_runtime_drift_audit')
TASK=Path('/mnt/storage/experiments/20261021_static_revisit/versions/v001/participant/pingpang')
sys.path.insert(0,str(TASK))
from core.trt import TrtModel
from participant.ball_detector import BallDetector
inp=Path('/mnt/storage/participant/pingpang/public_data')
e=next(v for v in json.loads((inp/'manifest.json').read_text())['videos'] if v['video_id']=='v000001')
w,h=e['width'],e['height'];sha=lambda x:hashlib.sha256(x).hexdigest()
engine=next(Path('/mnt/storage/experiments/20261020_three_tracks_integration_codex_v001/runs/full_v002_reverse/threeclass/trt_cache').rglob('*.engine'))
cases=[]; torch.cuda.set_device(0); model=TrtModel(engine);models={0:model}
for name,pre in [('gpu',['-hwaccel','cuda']),('software',[]),('gpu_no_cpu_simd',['-cpuflags','0','-hwaccel','cuda'])]:
 cmd=['ffmpeg','-hide_banner','-loglevel','error',*pre,'-i',str(inp/e['path']),'-frames:v','3','-f','rawvideo','-pix_fmt','rgb24','-']
 p=subprocess.run(cmd,capture_output=True);assert p.returncode==0,p.stderr
 frames=np.frombuffer(p.stdout,np.uint8).reshape(3,h,w,3)
 variants=[(0,True),(0,False)] if name=='gpu' else [(0,True)]
 if name=='gpu':variants.append((1,True))
 for device,optimized in variants:
  torch.cuda.set_device(device);cv2.setUseOptimized(optimized)
  if device not in models:models[device]=TrtModel(engine)
  ih=[];oh=[]
  def infer(x):
   ih.append(sha(x.tobytes()));y=models[device].infer(x);oh.append(sha(y.tobytes()));return y
  det=BallDetector(infer,TASK/'participant/weights/ball.onnx')
  preds=[det.detect(x,w,h) for x in frames]
  cases.append(dict(decode=name,device=device,opencv_optimized=optimized,frame_sha256=[sha(x.tobytes()) for x in frames],input_sha256=ih,heat_sha256=oh,detections=preds))
torch.cuda.synchronize();(ROOT/'probe_sources.json').write_text(json.dumps({'cases':cases},indent=2)+'\n');print(json.dumps(cases))
