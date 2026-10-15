"""Explicit candidate entry, isolated output, source/asset evidence and exit status."""
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys

def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()
def main():
    os.environ.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8')
    ap=argparse.ArgumentParser()
    ap.add_argument('--task-root',required=True,type=pathlib.Path)
    ap.add_argument('--input',required=True,type=pathlib.Path)
    ap.add_argument('--output',required=True,type=pathlib.Path)
    ap.add_argument('--threads',type=int,default=4)
    args=ap.parse_args()
    task=args.task_root.resolve(); out=args.output.resolve(); source=pathlib.Path(__file__).resolve().parent
    out.mkdir(parents=True,exist_ok=False)
    files=[*task.glob('participant/bb_bytetrack_v1/*'),task/'participant/configs/bb_bytetrack_v1.json',
        task/'participant/solution.py',task/'participant/player_detector.py',task/'participant/tracker.py',
        task/'participant/weights/player.onnx',args.input/'manifest.json',args.input/'gt_public.jsonl']
    hashes={str(f):sha(f) for f in files if f.is_file()}
    for log_name in ['integrity_before']:
        with (out/(log_name+'.log')).open('w',encoding='utf-8') as log:
            chk=subprocess.run([sys.executable,str(task/'integrity.py'),'--verify'],stdout=log,stderr=subprocess.STDOUT)
        if chk.returncode: raise SystemExit('Official integrity check failed')
    config=json.loads((task/'participant/configs/bb_bytetrack_v1.json').read_text(encoding='utf-8'))
    protocol={'frozen_at':datetime.datetime.now().astimezone().isoformat(),'solution':'participant.bb_bytetrack_v1.solution:Solution',
        'config':config,'hashes_before':hashes,'platform':'Windows ORT CPU4/PyAV; not official platform score or speed',
        'scope':'Only tracker changed; detector weights/threshold/NMS/top-k fixed; no training, ReID or scene gate',
        'timing_note':'Full pipeline includes detection-cache observer; cache-only replay timing must not be compared to full inference',
        'git_base':subprocess.check_output(['git','rev-parse','HEAD'],cwd=task,text=True).strip()}
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    env=os.environ.copy(); env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',BB_TASK_ROOT=str(task),
        BB_ORT_THREADS=str(args.threads),BB_DETECTION_CACHE=str(out/'detections.jsonl'))
    cmd=[sys.executable,'-u',str(source/'execute_local.py'),'--input',str(args.input.resolve()),
        '--output',str(out/'output'),'--solution',protocol['solution'],'--decoder','cpu','--timeout-sec','7200']
    process={'command':cmd,'started_at':protocol['frozen_at']}
    with (out/'console.log').open('w',encoding='utf-8') as log:
        p=subprocess.Popen(cmd,cwd=task,stdout=log,stderr=subprocess.STDOUT,env=env)
        process['pid']=p.pid
        (out/'process.json').write_text(json.dumps(process,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Candidate started, PID',p.pid,flush=True); rc=p.wait()
    process.update(exit_code=rc,finished_at=datetime.datetime.now().astimezone().isoformat())
    (out/'process.json').write_text(json.dumps(process,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'integrity_after.log').open('w',encoding='utf-8') as log:
        chk=subprocess.run([sys.executable,str(task/'integrity.py'),'--verify'],stdout=log,stderr=subprocess.STDOUT)
    changes=[f for f,h in hashes.items() if sha(pathlib.Path(f))!=h]
    (out/'verification.json').write_text(json.dumps({'files_changed_during_run':changes,'framework_integrity_exit':chk.returncode},indent=2),encoding='utf-8')
    print('Candidate finished, exit',rc,flush=True)
    return rc or chk.returncode or bool(changes)
if __name__=='__main__': raise SystemExit(main())
