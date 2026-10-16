"""One finite checked feature-extraction and two-model development pilot batch."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from common import ROOT,EXP,VERSION,read,dump,sha,now,check_lock

def hydrate_assets():
    registry=read(EXP/'EXTERNAL_ASSETS.json')
    for asset in registry['assets']:
        target=EXP/asset['target']
        if target.exists():
            if sha(target)!=asset['sha256']:raise ValueError('Existing asset mismatch: '+str(target))
            continue
        sources=[ROOT/path for path in asset['source_candidates']]
        good=next((p for p in sources if p.is_file() and sha(p)==asset['sha256']),None)
        if good is None:raise FileNotFoundError('Verified asset unavailable: '+asset['target'])
        target.parent.mkdir(parents=True,exist_ok=True);target.symlink_to(good.resolve())

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--trt-cache',type=Path,required=True)
    ap.add_argument('--plan',action='store_true');a=ap.parse_args()
    if a.plan:
        print(json.dumps(dict(checks='GPU tasks, CPU quota >=8, both official integrity/env, frozen inputs/assets',
            feature_extraction_videos=154,canonical_valid_frames=18293,continuous_segments=230,
            training=dict(arms=['linear','temporal'],seeds=[20261016],epochs_per_arm=80,device='cpu'),
            confirmation_evaluation=False,public_evaluation=False,new_production_output=False),indent=2));return
    out=EXP/'runs'/a.run;out.mkdir(parents=True,exist_ok=False);state=dict(status='running',pid=os.getpid(),started_at=now(),active_pid=None)
    dump(out/'run_status.json',state)
    def call(name,args):
        dump(out/(name+'_command.json'),dict(args=args))
        with (out/(name+'.log')).open('x',encoding='utf-8') as log:
            p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
            state['active_pid']=p.pid;dump(out/'run_status.json',state);code=p.wait()
        state['active_pid']=None;dump(out/'run_status.json',state);(out/(name+'.exit_code.txt')).write_bytes((str(code)+'\n').encode())
        if code:raise RuntimeError(name+' failed: '+str(code))
    try:
        call('gpu_list',['nvidia-smi','-L']);call('gpu_tasks',['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'])
        if (out/'gpu_tasks.log').read_text().strip():raise RuntimeError('Existing GPU task; inspect ownership before running')
        call('processes',['ps','-eo','pid,ppid,comm,etimes'])
        budget=len(os.sched_getaffinity(0));quota=Path('/sys/fs/cgroup/cpu.max')
        if quota.exists():
            q,period=quota.read_text().split()
            if q!='max':budget=min(budget,int(q)/int(period))
        else:
            q=Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us');period=Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us')
            if not (q.exists() and period.exists()):raise RuntimeError('CPU quota unknown; inspect before starting fixed 8 workers')
            if int(q.read_text())>0:budget=min(budget,int(q.read_text())/int(period.read_text()))
        dump(out/'resource_budget.json',dict(effective_cpu_budget=budget,workers=8))
        if budget<8:raise RuntimeError('Insufficient verified CPU quota for fixed 8 workers')
        for task in ('pingpang','basketball'):
            call(task+'_integrity',[sys.executable,str(ROOT/'participant'/task/'integrity.py'),'--verify'])
            call(task+'_environment',[sys.executable,str(ROOT/'participant'/task/'scripts/check_env.py')])
        hydrate_assets();check_lock();protocol=read(EXP/'protocol.json')
        if sha(EXP/'prepared/dataset.json')!=protocol['dataset_sha256']:raise ValueError('Prepared inputs changed')
        call('local_contracts',[sys.executable,str(EXP/'code/check_local.py'),'--run-id',a.run+'_contracts'])
        call('extract',[sys.executable,str(EXP/'code/extract.py'),'--run',a.run+'_features','--trt-cache',str(a.trt_cache)])
        call('pilot',[sys.executable,str(EXP/'code/train.py'),'--cache-run',a.run+'_features','--output',a.run+'_pilot','--seed','20261016'])
        check_lock();state.update(status='pilot_completed',exit_code=0,finished_at=now(),confirmation_evaluated=False,public_scoring=False)
    except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:dump(out/'run_status.json',state);(out/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
