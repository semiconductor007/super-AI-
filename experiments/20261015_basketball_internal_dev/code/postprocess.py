"""Record sequential comparison, rendering and report commands after successful inference."""
import argparse, datetime, json, os, pathlib, subprocess, sys

def main():
    ap=argparse.ArgumentParser()
    for name in ['task-root','input','run','trackeval','output']:
        ap.add_argument('--'+name,required=True,type=pathlib.Path)
    a=ap.parse_args(); src=pathlib.Path(__file__).resolve().parent
    proc=json.loads((a.run/'process.json').read_text(encoding='utf-8'))
    assert proc['exit_code']==0
    logdir=a.output/'postprocess_logs'; logdir.mkdir(parents=True,exist_ok=False)
    steps=[('compare',[str(src/'compare_dev.py'),'--task-root',str(a.task_root),'--input',str(a.input),
        '--run',str(a.run),'--trackeval',str(a.trackeval),'--output',str(a.output/'analysis')]),
        ('render',[str(src/'render_comparison.py'),'--input',str(a.input),
        '--baseline-pred',str(a.output/'analysis/B0_replay_predictions.jsonl'),
        '--candidate-pred',str(a.run/'output/predictions.jsonl'),'--output',str(a.output/'view')]),
        ('report',[str(src/'build_report.py'),'--input',str(a.input),'--run',str(a.run),
        '--analysis',str(a.output/'analysis'),'--view',str(a.output/'view'),'--output',str(a.output)])]
    evidence=[]; env=os.environ.copy(); env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    for name,args in steps:
        cmd=[sys.executable,'-u',*args]
        item={'step':name,'command':cmd,'started_at':datetime.datetime.now().astimezone().isoformat()}
        evidence.append(item)
        with (logdir/(name+'.log')).open('x',encoding='utf-8') as log:
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env)
            item['pid']=p.pid
            (logdir/'processes.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
            print(name,'started PID',p.pid,flush=True)
            rc=p.wait()
        item.update(exit_code=rc,finished_at=datetime.datetime.now().astimezone().isoformat())
        (logdir/'processes.json').write_text(json.dumps(evidence,ensure_ascii=False,indent=2),encoding='utf-8')
        print(name,'finished',rc,flush=True)
        if rc: return rc
    return 0

if __name__=='__main__':
    raise SystemExit(main())
