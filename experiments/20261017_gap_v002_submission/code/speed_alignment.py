"""Finite environment-alignment checks; immutable algorithm, warm engines, fresh outputs."""
import datetime,hashlib,importlib.metadata as metadata,json,os,shutil,subprocess,sys,time
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission');OUT=EXP/'runs/speed_alignment_v001';PY=sys.executable
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    OUT.mkdir(exist_ok=False);state=dict(status='waiting_for_acceptance',pid=os.getpid(),started_at=now(),completed=[],active_pid=None)
    dump(OUT/'run_status.json',state)
    env=os.environ.copy();env.pop('SOLUTION',None);env.pop('Z_AUTO_FINISH_WORKERS',None)
    env['PATH']='/opt/conda/envs/conda_env/bin:'+env['PATH'];env['LD_LIBRARY_PATH']='/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    def call(name,args,cwd='/participant'):
        dump(OUT/(name+'_command.json'),dict(args=args,cwd=cwd))
        with (OUT/(name+'.log')).open('x') as log:
            p=subprocess.Popen(args,cwd=cwd,env=env,stdout=log,stderr=subprocess.STDOUT)
            state.update(status='running',stage=name,active_pid=p.pid);dump(OUT/'run_status.json',state);rc=p.wait()
        (OUT/(name+'.exit_code.txt')).write_text(str(rc)+'\n')
        if rc:raise RuntimeError(name+' failed: '+str(rc))
        state['completed'].append(name);state['active_pid']=None;dump(OUT/'run_status.json',state)
    def infer(name,task='pingpang'):
        output=OUT/name;output.mkdir();cache=EXP/'runs/acceptance_v001/joint'/task/'trt_cache'
        shutil.copytree(cache,output/'trt_cache')
        call(name,[PY,f'/participant/{task}/run.py','--input',str(EXP/'public_inputs_v002'/task),
            '--output',str(output),'--solution','participant.solution:Solution','--decoder','gpu'])
        s=json.loads((output/'run_status.json').read_text());assert s['status']=='ok' and s['validation']['n_errors']==0
        return s
    try:
        deadline=time.monotonic()+900
        while time.monotonic()<deadline:
            acceptance=json.loads((EXP/'runs/acceptance_v001/run_status.json').read_text())
            if acceptance['status']!='running':break
            time.sleep(1)
        else:raise TimeoutError('Existing acceptance did not finish')
        assert acceptance['status']=='ok'
        dump(OUT/'environment_before.json',{n:metadata.version(n) for n in ('torch','numpy','av','opencv-python-headless','scipy','onnxruntime-gpu','tensorrt')})
        assert metadata.version('opencv-python-headless')=='4.10.0.84'
        results={'opencv410_repeat':infer('opencv410_repeat')}
        call('align_opencv',[PY,'-m','pip','install','--no-deps','opencv-python-headless==4.11.0.86'])
        assert metadata.version('opencv-python-headless')=='4.11.0.86'
        dump(OUT/'environment_after.json',{n:metadata.version(n) for n in ('torch','numpy','av','opencv-python-headless','scipy','onnxruntime-gpu','tensorrt')})
        for task in ('pingpang','basketball'):call(task+'_environment_411',[PY,f'/participant/{task}/scripts/check_env.py'])
        results['opencv411_A']=infer('opencv411_A');results['opencv411_B']=infer('opencv411_B')
        results['basketball411']=infer('basketball411','basketball')
        sys.path.insert(0,str(EXP/'code'));from frozen_scorer import evaluate
        reports={};reference=[json.loads(s) for s in (EXP/'runs/acceptance_v001/joint/pingpang/predictions.jsonl').read_text().splitlines()]
        for name,s in results.items():
            if name.startswith('basketball'):continue
            r=OUT/name;data=EXP/'public_inputs_v002/pingpang'
            score=evaluate(data/'manifest.json',data/'gt_public.jsonl',r/'predictions.jsonl',r/'run_status.json');dump(r/'score.json',score)
            actual=[json.loads(line) for line in (r/'predictions.jsonl').read_text().splitlines()]
            reports[name]=dict(performance=s['performance'],timing=s['timing'],scores=score['scores'],predictions_semantically_equal_to_first_410=actual==reference)
        wrapper=Path('/opt/gap_v002_20261016');manifest=json.loads((wrapper/'PACKAGE_MANIFEST.json').read_text())['files']
        for name,value in manifest.items():
            p=Path('/participant')/Path(name).relative_to('participant') if name.startswith('participant/') else wrapper/name
            assert hashlib.sha256(p.read_bytes()).hexdigest()==value['sha256'],name
        dump(OUT/'comparison.json',dict(scope='New-host repeat and historical OpenCV alignment; not a pure causal ABBA proof or hidden score',runs=reports,verified_package_files=len(manifest),algorithm_changes=0))
        state.update(status='ok',exit_code=0,finished_at=now())
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        dump(OUT/'run_status.json',state);(OUT/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
if __name__=='__main__':main()
