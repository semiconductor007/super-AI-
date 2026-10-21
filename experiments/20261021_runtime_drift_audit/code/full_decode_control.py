"""One diagnostic full baseline run with FFmpeg CPU optimizations disabled.

This is not a submission setting or an algorithm candidate. Official files remain
unchanged; a process-local PATH wrapper is used only by this diagnostic child.
"""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path
ROOT=Path('/mnt/storage/experiments/20261021_runtime_drift_audit')
EXP=Path('/mnt/storage/experiments/20261021_static_revisit')
TASK=EXP/'versions/v001/participant/pingpang'
OUT=ROOT/'runs/no_cpu_simd_baseline'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def verify():
 for row in json.loads((EXP/'runtime_manifest.json').read_text())['files']:
  assert sha(EXP/'versions/v001/participant'/row['path'])==row['sha256'],row['path']
verify()
gpu=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True)
assert gpu.returncode==0 and not gpu.stdout.strip(),gpu.stdout+gpu.stderr
OUT.mkdir(parents=True,exist_ok=False)
bindir=ROOT/'diagnostic_bin';bindir.mkdir(exist_ok=False)
wrapper=bindir/'ffmpeg';wrapper.write_text('#!/bin/sh\nexec /usr/bin/ffmpeg -cpuflags 0 "$@"\n');wrapper.chmod(0o755)
seed=Path('/mnt/storage/experiments/20261020_three_tracks_integration_codex_v001/runs/full_v002_reverse/threeclass/trt_cache')
shutil.copytree(seed,OUT/'trt_cache')
engines=[]
for parent in ['20261020_three_tracks_integration_codex_v001','20261021_static_revisit']:
 for p in sorted((Path('/mnt/storage/experiments')/parent/'runs').rglob('*.engine')):
  engines.append({'path':str(p),'sha256':sha(p),'bytes':p.stat().st_size})
env=os.environ.copy();env['PATH']=str(bindir)+os.pathsep+env['PATH'];env['PYTHONPATH']=str(TASK);env['PYTHONDONTWRITEBYTECODE']='1';env.pop('SOLUTION',None)
cmd=[sys.executable,'run.py','--input','/mnt/storage/participant/pingpang/public_data','--output',str(OUT),'--solution','participant.ds_unified_v001.solution:ThreeClassSolution','--decoder','gpu','--timeout-sec','1200']
receipt={'purpose':'diagnostic only; no algorithm/default/framework modification','argv':cmd,'cwd':str(TASK),'ffmpeg_wrapper':wrapper.read_text(),'engine_files':engines,'start':time.time(),'pid':os.getpid()}
(ROOT/'full_control_receipt.json').write_text(json.dumps(receipt,indent=2))
with (ROOT/'full_control_console.log').open('x') as f:
 result=subprocess.run(cmd,cwd=TASK,env=env,stdout=f,stderr=subprocess.STDOUT)
receipt.update(end=time.time(),exit_code=result.returncode)
if result.returncode==0:
 score=subprocess.run([sys.executable,str(EXP/'code/frozen_scorer.py'),'--manifest','/mnt/storage/participant/pingpang/public_data/manifest.json','--gt','/mnt/storage/participant/pingpang/public_data/gt_public.jsonl','--predictions',str(OUT/'predictions.jsonl'),'--run-status',str(OUT/'run_status.json'),'--output',str(OUT/'score.json')],capture_output=True,text=True)
 receipt['scorer_exit_code']=score.returncode;receipt['scorer_stdout']=score.stdout;receipt['scorer_stderr']=score.stderr
verify();receipt['runtime_after_verified']=True
receipt['gpu_after']=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True).stdout
(ROOT/'full_control_receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
