"""One official-entry recheck with resource observations; no algorithm tuning."""
import datetime,json,os,shutil,subprocess,time,sys
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission')
OUT=EXP/'runs/joint_recheck_v001'
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def sample():
    d={'at':now(),'loadavg':Path('/proc/loadavg').read_text().strip(),'cpu_stat':Path('/proc/stat').read_text().splitlines()[0]}
    for n in ('cpu.stat','cpu.cfs_quota_us','cpu.cfs_period_us'):
        d[n]=Path('/sys/fs/cgroup/cpu,cpuacct',n).read_text().strip()
    d['cpuacct.usage']=Path('/sys/fs/cgroup/cpu,cpuacct/cpuacct.usage').read_text().strip()
    r=subprocess.run(['nvidia-smi','--query-gpu=index,utilization.gpu,utilization.memory,clocks.sm,temperature.gpu,power.draw,pstate','--format=csv,noheader'],capture_output=True,text=True)
    d['gpu']={'rc':r.returncode,'stdout':r.stdout,'stderr':r.stderr}
    return d
def main():
    OUT.mkdir(exist_ok=False)
    prior=json.loads((EXP/'runs/speed_alignment_v001/run_status.json').read_text());assert prior['status']=='ok'
    r=subprocess.run(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],capture_output=True,text=True)
    dump(OUT/'gpu_preflight.json',{'rc':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
    assert r.returncode==0 and not r.stdout.strip(),'Inspect existing compute task'
    for task in ('pingpang','basketball'):
        output=OUT/'joint'/task;output.mkdir(parents=True)
        shutil.copytree(EXP/'runs/acceptance_v001/joint'/task/'trt_cache',output/'trt_cache')
    env=os.environ.copy()
    for key in ('SOLUTION','DECODER','Z_AUTO_FINISH_WORKERS'):env.pop(key,None)
    env['PATH']='/opt/conda/envs/conda_env/bin:'+env['PATH']
    args=['/participant/run_all.sh',str(EXP/'public_inputs_v002'),str(OUT/'joint')]
    dump(OUT/'command.json',{'args':args,'cwd':'/participant','cleared_overrides':['SOLUTION','DECODER','Z_AUTO_FINISH_WORKERS']})
    state={'status':'running','pid':os.getpid(),'started_at':now(),'active_pid':None}
    dump(OUT/'run_status.json',state)
    samples=[sample()]
    try:
        with (OUT/'console.log').open('x') as log:
            p=subprocess.Popen(args,cwd='/participant',env=env,stdout=log,stderr=subprocess.STDOUT)
            state['active_pid']=p.pid;dump(OUT/'run_status.json',state)
            while p.poll() is None:
                samples.append(sample());time.sleep(5)
            rc=p.wait()
        state['active_pid']=None
        (OUT/'exit_code.txt').write_text(str(rc)+'\n');assert rc==0,rc
        sys.path.insert(0,str(EXP/'code'));from frozen_scorer import evaluate
        source=EXP/'public_inputs_v002/pingpang';target=OUT/'joint/pingpang'
        score=evaluate(source/'manifest.json',source/'gt_public.jsonl',target/'predictions.jsonl',target/'run_status.json');dump(OUT/'public_score.json',score)
        for task in ('pingpang','basketball'):
            actual=json.loads((OUT/'joint'/task/'run_status.json').read_text())
            assert actual['status']=='ok' and actual['validation']['n_errors']==0
        previous=[json.loads(line) for line in (EXP/'runs/acceptance_v001/joint/pingpang/predictions.jsonl').read_text().splitlines()]
        current=[json.loads(line) for line in (target/'predictions.jsonl').read_text().splitlines()]
        dump(OUT/'prediction_equality.json',{'equal_to_acceptance_v001':previous==current});assert previous==current
        state.update(status='ok',exit_code=0)
    except BaseException as ex:
        state.update(status='failed',error=repr(ex),exit_code=1);raise
    finally:
        samples.append(sample());dump(OUT/'resource_samples.json',{'scope':'Observations during one new run; cannot identify the unmonitored original 43 FPS cause','samples':samples})
        state['finished_at']=now();dump(OUT/'run_status.json',state)
if __name__=='__main__':main()
