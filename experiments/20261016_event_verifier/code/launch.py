"""Persistent Linux batch; explicit call only after the user's power-on."""
import argparse,os,subprocess,sys
from common import EXP,dump,now

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',required=True);ap.add_argument('--trt-cache',required=True);a=ap.parse_args()
    if os.name!='posix':raise RuntimeError('Launch on the rental Linux server')
    if (EXP/'runs'/a.run).exists():raise FileExistsError(a.run)
    logs=EXP/'logs';logs.mkdir(exist_ok=True);log=logs/(a.run+'.log');pidfile=logs/(a.run+'.pid.json')
    if pidfile.exists():raise FileExistsError(pidfile)
    args=[sys.executable,str(EXP/'code/run_server.py'),'--run',a.run,'--trt-cache',a.trt_cache]
    with log.open('x',encoding='utf-8') as stream:
        p=subprocess.Popen(args,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True,stdin=subprocess.DEVNULL)
    dump(pidfile,dict(pid=p.pid,args=args,started_at=now(),log=str(log)))
    print(p.pid,flush=True)

if __name__=='__main__':main()
