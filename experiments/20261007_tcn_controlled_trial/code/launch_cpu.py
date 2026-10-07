"""Exclusive detached CPU comparison; reuse the completed frozen A0 cache."""
import argparse,os,subprocess,sys
from common import EXP,dump,now,run_path
def main():
    p=argparse.ArgumentParser();p.add_argument('--run',required=True);p.add_argument('--worker',action='store_true');a=p.parse_args();run_path(a.run)
    logs=EXP/'logs';logs.mkdir(exist_ok=True);marker=logs/(a.run+'.launch.json')
    if a.worker:
        command=[sys.executable,str(EXP/'code/train_cpu.py'),'--run',a.run,'--cache','trial_v1_a0']
        try:
            with (logs/(a.run+'.log')).open('wb') as log:
                rc=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT).returncode
        except Exception as exc:rc=1;dump(logs/(a.run+'.error.json'),dict(error=repr(exc)))
        (logs/(a.run+'.rc')).write_text(str(rc)+'\n',encoding='utf-8');sys.exit(rc)
    # Claim before spawning. Worker accepts this claim; repeat parent fails.
    with marker.open('x',encoding='utf-8') as f:f.write('claimed\n')
    try:
        command=[sys.executable,__file__,'--run',a.run,'--worker']
        with (logs/(a.run+'.driver.log')).open('wb') as log:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        dump(marker,dict(status='started',pid=child.pid,run=a.run,command=command,started_at=now()))
    except Exception as exc:dump(marker,dict(status='launch_failed',error=repr(exc)));raise
    print('started',child.pid,flush=True)
if __name__=='__main__':main()
