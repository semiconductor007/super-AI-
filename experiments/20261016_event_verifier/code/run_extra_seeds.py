"""Run the two predeclared seeds after inspecting a promising pilot."""
import os,subprocess,sys
from common import EXP,dump,read,now,check_lock

def main():
    out=EXP/'runs/pilot_extra_seeds_v001';out.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',pid=os.getpid(),started_at=now(),completed_seeds=[],active_pid=None,
               decision='First seed development conditional macro-F1 temporal .93072 vs linear .82524; run predeclared seeds, no confirmation evaluation')
    dump(out/'run_status.json',state)
    try:
        check_lock()
        for seed in (20261017,20261018):
            args=[sys.executable,str(EXP/'code/train.py'),'--cache-run','pilot_v001_features','--output','pilot_v001_seed'+str(seed),'--seed',str(seed)]
            dump(out/(str(seed)+'_command.json'),dict(args=args))
            with (out/(str(seed)+'.log')).open('x',encoding='utf-8') as log:
                p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT)
                state['active_pid']=p.pid;dump(out/'run_status.json',state);rc=p.wait()
            (out/(str(seed)+'.exit_code.txt')).write_bytes((str(rc)+'\n').encode())
            if rc:raise RuntimeError('Seed failed: '+str(seed))
            state['completed_seeds'].append(seed);state['active_pid']=None;dump(out/'run_status.json',state)
        check_lock();state.update(status='ok',exit_code=0,finished_at=now(),confirmation_evaluated=False)
    except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:dump(out/'run_status.json',state);(out/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
