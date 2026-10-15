"""Prepared v005/v006 complete ABBA benchmark. Explicit preflight required."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime,timezone,timedelta
from pathlib import Path


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):p.write_bytes((json.dumps(x,indent=2)+'\n').encode())
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',required=True)
    ap.add_argument('--trt-cache-from',default='full_v001');ap.add_argument('--plan',action='store_true');a=ap.parse_args()
    w=a.workspace;e=w/'experiments/20261015_z_auto_trial';run=e/'runs'/a.run_id
    commands=[]
    for name,version,module in [('Old_A','v005','participant.z_auto_v001.solution:Solution'),('New_A','v006','participant.z_auto_v001.solution:Solution'),
        ('New_B','v006','participant.z_auto_v001.solution:Solution'),('Old_B','v005','participant.z_auto_v001.solution:Solution')]:
        task=e/'versions'/version/'participant/pingpang'
        commands.append(dict(arm=name,version=version,module=module,cwd=str(task),args=[sys.executable,str(task/'run.py'),
            '--input',str(w/'participant/pingpang/public_data'),'--output',str(run/name),'--solution',module,'--decoder','gpu']))
    if a.plan:print(json.dumps(dict(commands=commands,training_runs=0),indent=2));return
    run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',pid=os.getpid(),started_at=now(),commands=commands,training_runs=0,
        full_inference_runs_completed=0,active_pid=None,source_manifests={v:sha(e/'versions'/v/'source_manifest.json') for v in ['v005','v006']},
        execution_sources={n:sha(e/'code'/n) for n in ['run_preserving.py','analyze_preserving.py','profile_preserving_server.py','profile_preserving_motion_server.py','inspect_cpu_capacity.py','hydrate_server.py','frozen_scorer.py']},
        cpu_count=os.cpu_count(),cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None)
    quota=Path('/sys/fs/cgroup/cpu.max');state['cgroup_cpu_max']=quota.read_text().strip() if quota.exists() else None
    from inspect_cpu_capacity import inspect
    state['cpu_capacity']=inspect();state['finish_workers']=state['cpu_capacity']['recommended_finish_workers']
    dump(run/'batch_status.json',state)
    def call(args,console,cwd=None,env=None):
        with console.open('x',encoding='utf-8') as output:
            process=subprocess.Popen(args,stdout=output,stderr=subprocess.STDOUT,cwd=cwd,env=env)
            state['active_pid']=process.pid;dump(run/'batch_status.json',state);code=process.wait()
        state['active_pid']=None;dump(run/'batch_status.json',state);return code
    try:
        for v in ['v005','v006']:
            assert call([sys.executable,str(e/'code/hydrate_server.py'),'--workspace',str(w),'--version',v],run/f'hydrate_{v}.log')==0
        # Network topology/weights and compatibility code are frozen. Only
        # table decoding control and CPU registration scheduling may differ.
        for n in ['backend_compat.py','motion_math.py','quality.py']:
            assert sha(e/'versions/v005/participant/pingpang/participant/z_auto_v001'/n)==sha(e/'versions/v006/participant/pingpang/participant/z_auto_v001'/n)
        assert call([sys.executable,str(e/'code/profile_preserving_motion_server.py'),'--workspace',str(w),'--output',str(run/'cpu_registration_check.json'),'--finish-workers',str(state['finish_workers'])],run/'cpu_registration_check.log')==0,'Same-input server registration changed'
        assert call([sys.executable,str(e/'code/profile_preserving_server.py'),'--workspace',str(w),'--output',str(run/'same_heat_check.json')],run/'same_heat_check.log')==0,'Same-heat original QC or coordinates changed'
        source=e/'runs'/a.trt_cache_from/'trt_shared_cache';assert source.is_dir()
        cache=run/'trt_shared_cache';cache.symlink_to(source.resolve(),target_is_directory=True)
        for command in commands:
            name=command['arm'];state['active_arm']=name;output=run/name;output.mkdir()
            (output/'trt_cache').symlink_to(cache.resolve(),target_is_directory=True)
            env=os.environ.copy();env.pop('SOLUTION',None);env.pop('Z_AUTO_FINISH_WORKERS',None);
            if command['version']=='v006':env['Z_AUTO_FINISH_WORKERS']=str(state['finish_workers'])
            env['PYTHONPATH']=command['cwd']+(os.pathsep+env['PYTHONPATH'] if env.get('PYTHONPATH') else '')
            before=subprocess.run(['nvidia-smi','--query-gpu=index,name,utilization.gpu,memory.used,temperature.gpu,clocks.sm','--format=csv'],capture_output=True,text=True)
            (output/'gpu_before.txt').write_text(before.stdout+before.stderr,encoding='utf-8')
            code=call(command['args'],output/'console.log',command['cwd'],env)
            (output/'exit_code.txt').write_bytes((str(code)+'\n').encode());state.setdefault('exit_codes',{})[name]=code
            if code:raise RuntimeError(name+' official run failed')
            state['full_inference_runs_completed']+=1;dump(run/'batch_status.json',state)
            assert call([sys.executable,str(e/'code/frozen_scorer.py'),'--manifest',str(w/'participant/pingpang/public_data/manifest.json'),
                '--gt',str(w/'participant/pingpang/public_data/gt_public.jsonl'),'--predictions',str(output/'predictions.jsonl'),
                '--run-status',str(output/'run_status.json'),'--output',str(output/'score.json')],output/'score_console.log')==0
        state['status']='inference_complete';dump(run/'batch_status.json',state)
        code=call([sys.executable,str(e/'code/analyze_preserving.py'),'--workspace',str(w),'--run-id',a.run_id],run/'analysis_console.log')
        assert code==0,'Comparison has differences; preserve results and diagnose'
        state.update(status='ok',exit_code=0,finished_at=now())
    except BaseException as ex:
        state.update(status='failed',exit_code=1,finished_at=now(),error=f'{type(ex).__name__}: {ex}');raise
    finally:
        state['active_pid']=None;dump(run/'batch_status.json',state);(run/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())


if __name__=='__main__':main()
