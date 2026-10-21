"""Fixed public-frame diagnostics; no parameter tuning or protected data."""
import hashlib, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT=Path('/mnt/storage/experiments/20261021_runtime_drift_audit')
TASK=Path('/mnt/storage/experiments/20261021_static_revisit/versions/v001/participant/pingpang')
sys.path.insert(0,str(TASK))
from core.trt import TrtModel
from participant.ball_detector import BallDetector
import torch

def sha(x): return hashlib.sha256(x).hexdigest()
def run(cmd):
 p=subprocess.run(cmd,capture_output=True); return {'returncode':p.returncode,'stdout':p.stdout.decode(errors='replace'),'stderr':p.stderr.decode(errors='replace')}
out={'purpose':'diagnose first divergent raw ball detection using first three frames of v000001 only', 'start':time.time(), 'cpu_count':os.cpu_count(), 'affinity':sorted(os.sched_getaffinity(0)), 'environment':{k:v for k,v in os.environ.items() if k in ['CUDA_VISIBLE_DEVICES','NVIDIA_TF32_OVERRIDE','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','LD_LIBRARY_PATH']}, 'ffmpeg':run(['ffmpeg','-version']), 'gpu':run(['nvidia-smi','--query-gpu=index,name,uuid,driver_version','--format=csv,noheader'])}
inp=Path('/mnt/storage/participant/pingpang/public_data')
manifest=json.loads((inp/'manifest.json').read_text()); entries=manifest['videos']
e=next(v for v in entries if v['video_id']=='v000001'); w,h=e['width'],e['height']
engine=next(Path('/mnt/storage/experiments/20261020_three_tracks_integration_codex_v001/runs/full_v002_reverse/threeclass/trt_cache').rglob('*.engine'))
out['engine_sha256']=sha(engine.read_bytes());out['video_sha256']=sha((inp/e['path']).read_bytes());out['cases']=[]
model=TrtModel(engine)
for name,options in [('default',[]),('filter1',['-filter_threads','1']),('filter16',['-filter_threads','16']),('filter32',['-filter_threads','32'])]:
 cmd=['ffmpeg','-hide_banner','-loglevel','error','-hwaccel','cuda','-i',str(inp/e['path']),*options,'-frames:v','3','-f','rawvideo','-pix_fmt','rgb24','-']
 p=subprocess.run(cmd,capture_output=True);assert p.returncode==0,p.stderr
 frames=np.frombuffer(p.stdout,np.uint8).reshape(3,h,w,3)
 case={'name':name,'command':cmd,'frame_sha256':[sha(x.tobytes()) for x in frames], 'repeat':[]}
 for repeat in range(2):
  ih=[];oh=[]
  def infer(x):
   ih.append(sha(x.tobytes()));y=model.infer(x);oh.append(sha(y.tobytes()));return y
  det=BallDetector(infer,TASK/'participant/weights/ball.onnx')
  preds=[det.detect(x,w,h) for x in frames]
  case['repeat'].append({'input_sha256':ih,'heat_sha256':oh,'detections':preds})
 out['cases'].append(case)
out['end']=time.time();(ROOT/'probe.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
