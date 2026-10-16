"""Launch a hidden breakaway Windows compute process with explicit command/PID/log evidence."""
import argparse,datetime,json,pathlib,subprocess,sys

def main(a):
    a.log_root.mkdir(parents=True,exist_ok=False)
    args=a.arguments[1:] if a.arguments[:1]==['--'] else a.arguments
    command=[str(a.python),'-u',str(a.script),*args]
    info=subprocess.STARTUPINFO(); info.dwFlags|=subprocess.STARTF_USESHOWWINDOW; info.wShowWindow=0
    report={'launched_at':datetime.datetime.now().astimezone().isoformat(),'command':command,'cwd':str(a.cwd),
        'stdout':str(a.log_root/'stdout.log'),'stderr':str(a.log_root/'stderr.log'),
        'creation_flags':'CREATE_BREAKAWAY_FROM_JOB|CREATE_NEW_PROCESS_GROUP|CREATE_NO_WINDOW'}
    try:
        with (a.log_root/'stdout.log').open('xb') as out,(a.log_root/'stderr.log').open('xb') as error:
            process=subprocess.Popen(command,cwd=str(a.cwd),stdin=subprocess.DEVNULL,stdout=out,stderr=error,
                startupinfo=info,creationflags=0x01000000|0x00000200|0x08000000,close_fds=True)
        report['launcher_child_pid']=process.pid; report['launch_exit_code']=0
    except BaseException as error:
        report['launch_exit_code']=1; report['error']=str(error)
        raise
    finally:
        (a.log_root/'launch.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['python','script','cwd','log-root']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    p.add_argument('arguments',nargs=argparse.REMAINDER)
    main(p.parse_args())
