"""Persistent official default-entry validation, finite tasks and separate logs."""
import datetime,json,os,subprocess,sys,shutil
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission');OUT=EXP/'runs/acceptance_v001'
PY='/opt/conda/envs/conda_env/bin/python'
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def dump(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    OUT.mkdir(exist_ok=False);env=os.environ.copy();env.pop('SOLUTION',None);env.pop('DECODER',None)
    env['PATH']='/opt/conda/envs/conda_env/bin:'+env['PATH'];env['LD_LIBRARY_PATH']='/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    state=dict(status='running',pid=os.getpid(),started_at=now(),completed=[],active_pid=None)
    dump(OUT/'run_status.json',state)
    stages=[]
    for task in ('pingpang','basketball'):
        stages.extend([(task+'_integrity',[PY,f'/participant/{task}/integrity.py','--verify']),
            (task+'_environment',[PY,f'/participant/{task}/scripts/check_env.py'])])
    for task in ('pingpang','basketball'):
        stages.append((task+'_solution',[PY,f'/participant/{task}/scripts/check_solution.py',
            '--input',str(EXP/'public_inputs_v002'/task),'--solution','participant.solution:Solution']))
    stages.append(('joint',['/participant/run_all.sh',str(EXP/'public_inputs_v002'),str(OUT/'joint')]))
    try:
        for name,args in stages:
            dump(OUT/(name+'_command.json'),dict(args=args,working_directory='/participant',solution_override=None))
            with (OUT/(name+'.log')).open('x') as log:
                p=subprocess.Popen(args,cwd='/participant',env=env,stdout=log,stderr=subprocess.STDOUT)
                state.update(stage=name,active_pid=p.pid);dump(OUT/'run_status.json',state);rc=p.wait()
            (OUT/(name+'.exit_code.txt')).write_text(str(rc)+'\n')
            if rc:raise RuntimeError(name+' failed: '+str(rc))
            state['completed'].append(name);state['active_pid']=None;dump(OUT/'run_status.json',state)
            if name.endswith('_solution'):
                task=name.removesuffix('_solution');src=Path('/participant')/task/'scripts/out_check_solution'
                if src.exists():shutil.copytree(src,OUT/(task+'_quick_output'))
        state.update(status='ok',exit_code=0,finished_at=now())
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        dump(OUT/'run_status.json',state);(OUT/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
if __name__=='__main__':main()
