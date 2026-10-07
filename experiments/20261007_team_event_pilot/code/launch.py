"""Detached server jobs with atomic launch ownership, logs and process exit codes."""
import argparse,json,os,subprocess,sys
from pathlib import Path
EXP=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser();p.add_argument('job',choices=['extract']);p.add_argument('--run',required=True);p.add_argument('--worker',action='store_true');a=p.parse_args()
    if not a.run.replace('_','').replace('-','').isalnum():raise ValueError('Run identifier only')
    logs=EXP/'logs';logs.mkdir(exist_ok=True);marker=logs/(a.run+'.launch.json')
    if a.worker:
        # Worker does not claim the parent's lock or reject the parent's marker.
        command=[sys.executable,str(EXP/'code'/f'{a.job}.py'),'--run',a.run]
        try:
            with (logs/(a.run+'.log')).open('wb') as output:
                result=subprocess.run(command,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT)
            rc=result.returncode
        except Exception as e:
            rc=1;(logs/(a.run+'.error.txt')).write_text(repr(e)+'\n',encoding='utf-8')
        (logs/(a.run+'.rc')).write_text(str(rc)+'\n',encoding='utf-8');sys.exit(rc)
    # Exclusive creation occurs BEFORE spawn; markers persist for audit.
    with marker.open('x',encoding='utf-8') as claim:claim.write(json.dumps(dict(status='launching',job=a.job,run=a.run,parent_pid=os.getpid()))+'\n')
    command=[sys.executable,__file__,a.job,'--run',a.run,'--worker']
    with (logs/(a.run+'.driver.log')).open('wb') as output:
        try:
            child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=output,stderr=subprocess.STDOUT,start_new_session=True)
        except Exception as e:
            marker.write_text(json.dumps(dict(status='launch_failed',error=repr(e)))+'\n');raise
    marker.write_text(json.dumps(dict(status='started',job=a.job,run=a.run,pid=child.pid,command=command))+'\n')
    print('started',child.pid,flush=True)
if __name__=='__main__':main()
