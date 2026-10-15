"""Official runner, three frozen arms, isolated outputs and shared new TRT cache."""
import argparse,importlib.util,json,os,subprocess,sys,time,hashlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',required=True);ap.add_argument('--version',default='v001');ap.add_argument('--trt-cache-from');ap.add_argument('--plan',action='store_true');a=ap.parse_args();w=a.workspace;exp=w/'experiments/20261015_z_auto_trial';version=exp/'versions'/a.version;task=version/'participant/pingpang';inputs=w/'participant/pingpang/public_data';run=exp/'runs'/a.run_id
 arms=[('Current2D','participant.e05_gap_v001.solution:Solution'),('AutoZ','participant.z_auto_v001.solution:PureSolution'),('Fusion','participant.z_auto_v001.solution:Solution')]
 commands=[dict(arm=name,module=module,args=[sys.executable,str(task/'run.py'),'--input',str(inputs),'--output',str(run/name),'--solution',module,'--decoder','gpu']) for name,module in arms]
 if a.plan:print(json.dumps(commands,indent=2));return
 run.mkdir(parents=True,exist_ok=False);state=dict(status='running',started_at=now(),pid=os.getpid(),commands=commands,version=a.version,trt_cache_from=a.trt_cache_from,execution_sources={name:hashlib.sha256((exp/'code'/name).read_bytes()).hexdigest() for name in ['run_full.py','hydrate_server.py','frozen_scorer.py']},training_runs=0,full_inference_runs_completed=0);log=run/'run.log'
 def save(): (run/'batch_status.json').write_text(json.dumps(state,indent=2)+'\n',encoding='utf-8')
 save()
 try:
  # Environment/integrity/GPU and competing tasks are checked before launch.
  subprocess.run([sys.executable,str(exp/'code/hydrate_server.py'),'--workspace',str(w),'--version',a.version],check=True)
  cache=run/'trt_shared_cache'
  if a.trt_cache_from:
   parent=exp/'runs'/a.trt_cache_from/'trt_shared_cache';assert parent.is_dir();cache.symlink_to(parent.resolve(),target_is_directory=True)
  else:cache.mkdir()
  env=os.environ.copy();env.pop('SOLUTION',None);env['PYTHONPATH']=str(task)+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
  for command in commands:
   output=run/command['arm'];output.mkdir();(output/'trt_cache').symlink_to(cache.resolve(),target_is_directory=True)
   with (output/'console.log').open('w',encoding='utf-8') as f:process=subprocess.Popen(command['args'],cwd=task,env=env,stdout=f,stderr=subprocess.STDOUT);state['active_pid']=process.pid;state['active_arm']=command['arm'];save();code=process.wait()
   (output/'exit_code.txt').write_text(str(code)+'\n');state.setdefault('exit_codes',{})[command['arm']]=code;save()
   if code:raise RuntimeError(command['arm']+' official runner failed: '+str(code))
   state['full_inference_runs_completed']+=1;save()
   scorer=exp/'code/frozen_scorer.py'
   subprocess.run([sys.executable,str(scorer),'--manifest',str(inputs/'manifest.json'),'--gt',str(inputs/'gt_public.jsonl'),'--predictions',str(output/'predictions.jsonl'),'--run-status',str(output/'run_status.json'),'--output',str(output/'score.json')],check=True,stdout=subprocess.DEVNULL)
  baseline={}
  for line in (run/'Current2D/predictions.jsonl').read_text().splitlines():
   if line.strip():p=json.loads(line);baseline.setdefault(p.pop('video_id'),[]).append(p)
  alignment=[]
  for d in (run/'Fusion/diagnostics').glob('*_events.json'):
   vid=d.name.removesuffix('_events.json');record=read(d);alignment.append(dict(video_id=vid,current2d_output_exact=record['automatic_z']['current_2d']==baseline.get(vid,[])))
  summary=dict(scores={name:read(run/name/'score.json')['scores'] for name,module in arms},performance={name:read(run/name/'score.json')['performance'] for name,module in arms},same_current2d_outputs_in_fusion=alignment,all_current2d_outputs_exact=all(r['current2d_output_exact'] for r in alignment) and len(alignment)==15,score_scope='Public development complete inference, not independent/hidden test')
  (run/'summary.json').write_text(json.dumps(summary,indent=2)+'\n');state.update(status='ok',finished_at=now(),exit_code=0)
 except BaseException as ex:state.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(ex).__name__}: {ex}');raise
 finally:state['active_pid']=None;save();(run/'exit_code.txt').write_text(str(state.get('exit_code'))+'\n')
if __name__=='__main__':main()
