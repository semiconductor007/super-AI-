"""Persistent finite official validation. Cold full run, then reuse engines for quick checks."""
import datetime,hashlib,json,os,shutil,subprocess,traceback
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_official_submission_diagnostic');OUT=EXP/'runs/acceptance_v001'
PY='/opt/conda/envs/conda_env/bin/python3'
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def main():
    OUT.mkdir(parents=True,exist_ok=False);state=dict(status='running',pid=os.getpid(),started_at=now(),completed=[])
    env=os.environ.copy()
    for key in ('SOLUTION','DECODER','Z_AUTO_FINISH_WORKERS'):env.pop(key,None)
    env['PATH']='/opt/conda/envs/conda_env/bin:'+env.get('PATH','/usr/bin:/bin')
    env['LD_LIBRARY_PATH']='/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    dump(OUT/'run_status.json',state)
    def run(label,args):
        dump(OUT/(label+'_command.json'),dict(args=args,cwd='/participant',solution_override=None))
        with (OUT/(label+'.log')).open('x') as log:
            p=subprocess.Popen(args,cwd='/participant',env=env,stdout=log,stderr=subprocess.STDOUT)
            state.update(stage=label,active_pid=p.pid);dump(OUT/'run_status.json',state);rc=p.wait()
        (OUT/(label+'.exit_code.txt')).write_text(str(rc)+'\n')
        if rc:raise RuntimeError(label+' exited '+str(rc))
        state['completed'].append(label);state['active_pid']=None;dump(OUT/'run_status.json',state)
    try:
        for task in ('pingpang','basketball'):
            run(task+'_integrity',[PY,f'/participant/{task}/integrity.py','--verify'])
            run(task+'_environment',[PY,f'/participant/{task}/scripts/check_env.py'])
        run('joint',['/participant/run_all.sh','/participant/input',str(OUT/'joint')])
        summary={}
        for task in ('pingpang','basketball'):
            status=json.loads((OUT/'joint'/task/'run_status.json').read_text())
            assert status['status']=='ok' and status['validation']['n_errors']==0
            assert all(v['status']=='ok' for v in status['videos'])
            summary[task]=dict(videos=len(status['videos']),performance=status['performance'],validation=status['validation'])
            quick=Path('/participant')/task/'scripts/out_check_solution'
            assert not quick.exists();quick.mkdir()
            shutil.copytree(OUT/'joint'/task/'trt_cache',quick/'trt_cache')
            run(task+'_solution',[PY,f'/participant/{task}/scripts/check_solution.py','--input',f'/participant/input/{task}','--solution','participant.solution:Solution'])
            shutil.copytree(quick,OUT/(task+'_quick'),ignore=shutil.ignore_patterns('trt_cache'))
        original=json.loads((EXP/'analysis/original_manifest.json').read_text())['files']
        for rel,row in original.items():
            p=Path('/')/rel;assert hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256'],rel
        dump(OUT/'summary.json',dict(tasks=summary,original_files_verified=len(original),official_score=None,official_startup_verified=False))
        state.update(status='ok',exit_code=0)
    except BaseException as e:
        state.update(status='failed',exit_code=1,error=repr(e),traceback=traceback.format_exc());raise
    finally:
        state.update(finished_at=now());dump(OUT/'run_status.json',state);(OUT/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
if __name__=='__main__':main()
