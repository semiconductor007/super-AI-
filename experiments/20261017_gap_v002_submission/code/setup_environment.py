"""Finite captain-instance installation of official fixed environment dependencies."""
import json,os,subprocess,sys,hashlib,datetime
from pathlib import Path
EXP=Path('/mnt/storage/experiments/20261017_gap_v002_submission')
OUT=EXP/'runs/environment_v001'
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def main():
    OUT.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',pid=os.getpid(),started_at=now(),active_pid=None,completed=[])
    save(OUT/'run_status.json',state)
    env=os.environ.copy();env['DEBIAN_FRONTEND']='noninteractive';env['PIP_DISABLE_PIP_VERSION_CHECK']='1'
    constraints=OUT/'constraints.txt';constraints.write_text('torch==2.1.2+cu118\nnumpy==1.26.4\nonnxruntime-gpu==1.18.1\n',encoding='utf-8')
    stages=[('apt_update',['apt-get','update']),('ffmpeg',['apt-get','install','-y','ffmpeg']),
        ('python_dependencies',[sys.executable,'-m','pip','install','-c',str(constraints),'av','numpy==1.26.4',
            'opencv-python-headless==4.10.0.84','scipy','onnx==1.16.2','onnxruntime-gpu==1.18.1',
            'tensorrt-libs==8.6.1','tensorrt-bindings==8.6.1','--extra-index-url','https://pypi.nvidia.com']),
        ('tensorrt_package',[sys.executable,'-m','pip','install','-c',str(constraints),'tensorrt==8.6.1','--no-build-isolation'])]
    try:
        for name,args in stages:
            save(OUT/(name+'_command.json'),dict(args=args))
            with (OUT/(name+'.log')).open('x',encoding='utf-8') as log:
                p=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)
                state.update(stage=name,active_pid=p.pid);save(OUT/'run_status.json',state);rc=p.wait()
            (OUT/(name+'.exit_code.txt')).write_text(str(rc)+'\n')
            if rc:raise RuntimeError(name+' failed with exit '+str(rc))
            state['completed'].append(name);state['active_pid']=None;save(OUT/'run_status.json',state)
        state.update(status='ok',exit_code=0,finished_at=now())
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        save(OUT/'run_status.json',state);(OUT/'exit_code.txt').write_text(str(state['exit_code'])+'\n')
if __name__=='__main__':main()
