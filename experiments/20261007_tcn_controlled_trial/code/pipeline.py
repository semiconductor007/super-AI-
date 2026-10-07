"""Sequential server gates, one extraction, then all six fixed comparisons."""
import argparse,os,subprocess,sys
from common import EXP,ROOT,dump,now,run_path

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);a=p.parse_args()
    out=run_path(a.run);out.mkdir(parents=True,exist_ok=False);started=now();done=[]
    def status(state,**extra):dump(out/'run_status.json',dict(status=state,pid=os.getpid(),started_at=started,completed_stages=done,**extra))
    stages=[('gpu_inventory',['nvidia-smi','-L'],ROOT),
      ('pingpang_integrity',[sys.executable,'pingpang/integrity.py','--verify'],ROOT/'participant'),
      ('basketball_integrity',[sys.executable,'basketball/integrity.py','--verify'],ROOT/'participant'),
      ('pingpang_environment',[sys.executable,'pingpang/scripts/check_env.py'],ROOT/'participant'),
      ('basketball_environment',[sys.executable,'basketball/scripts/check_env.py'],ROOT/'participant'),
      ('torch_smoke',[sys.executable,str(EXP/'code/train.py'),'--run',a.run+'_smoke','--smoke-only'],ROOT),
      ('a0_inputs',[sys.executable,str(EXP/'code/extract_a0.py'),'--run',a.run+'_a0'],ROOT),
      ('tcn_comparison',[sys.executable,str(EXP/'code/train.py'),'--run',a.run+'_train','--cache',a.run+'_a0'],ROOT)]
    status('preflight');dump(out/'commands.json',[dict(stage=k,command=c,cwd=str(w)) for k,c,w in stages])
    try:
        for name,command,cwd in stages:
            status('running',active_stage=name);print('stage',name,flush=True)
            with (out/(name+'.log')).open('wb') as log:
                result=subprocess.run(command,cwd=str(cwd),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
            (out/(name+'.rc')).write_text(str(result.returncode)+'\n',encoding='utf-8')
            if result.returncode:raise RuntimeError(f'{name} failed: exit {result.returncode}; no next stage launched')
            done.append(name)
        status('ok',exit_code=0,finished_at=now(),official_full_inference=False,production_ready=False)
    except Exception as exc:
        status('failed',exit_code=1,finished_at=now(),error=repr(exc));raise
if __name__=='__main__':main()
