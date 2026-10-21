"""Check decoded YUV versus RGB without any learned model or labels."""
import subprocess,hashlib,json
from pathlib import Path
import numpy as np
root=Path('/mnt/storage/experiments/20261021_runtime_drift_audit');inp=Path('/mnt/storage/participant/pingpang/public_data')
e=next(v for v in json.loads((inp/'manifest.json').read_text())['videos'] if v['video_id']=='v000001')
rows=[]
for fmt in ['yuv420p','rgb24']:
 ref=None
 for name,flags in [('default',[]),('no_simd',['-cpuflags','0']),('no_avx2',['-cpuflags','-avx2']),('no_avx512',['-cpuflags','-avx512'])]:
  cmd=['/usr/bin/ffmpeg','-hide_banner','-loglevel','error',*flags,'-hwaccel','cuda','-i',str(inp/e['path']),'-frames:v','3','-f','rawvideo','-pix_fmt',fmt,'-']
  p=subprocess.run(cmd,capture_output=True)
  if p.returncode:rows.append(dict(format=fmt,case=name,error=p.stderr.decode()));continue
  a=np.frombuffer(p.stdout,np.uint8)
  if ref is None:ref=a
  delta=np.abs(a.astype(np.int16)-ref.astype(np.int16))
  rows.append(dict(format=fmt,case=name,sha256=hashlib.sha256(p.stdout).hexdigest(),bytes=len(p.stdout),different_bytes=int(np.count_nonzero(delta)),max_byte_difference=int(delta.max()),mean_byte_difference=float(delta.mean())))
result={'rows':rows,'cpu':subprocess.run(['lscpu'],capture_output=True,text=True).stdout}
(root/'pixel_probe.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(rows))
