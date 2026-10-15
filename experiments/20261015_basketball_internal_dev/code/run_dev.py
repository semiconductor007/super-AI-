"""Frozen dev-only run through the official framework; no label access in inference."""
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    for name in ['task-root','input','split','output']:
        ap.add_argument('--'+name, required=True, type=pathlib.Path)
    ap.add_argument('--threads',type=int,default=4)
    a=ap.parse_args()
    task=a.task_root.resolve(); out=a.output.resolve(); src=pathlib.Path(__file__).resolve().parent
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['name']=='basketball-internal-dev'
    assert manifest['counts']['videos']==9 and manifest['counts']['frames']==6750
    assert len(manifest['videos'])==9 and sum(v['n_frames'] for v in manifest['videos'])==6750
    assert len({v['game'] for v in manifest['videos']})==5
    for v in manifest['videos']:
        assert (a.input/v['path']).is_file()
    out.mkdir(parents=True,exist_ok=False)
    files=[*task.glob('participant/bb_bytetrack_v1/*'),task/'participant/configs/bb_bytetrack_v1.json',
        task/'participant/solution.py',task/'participant/player_detector.py',task/'participant/tracker.py',
        task/'participant/weights/player.onnx',a.input/'manifest.json',a.input/'gt.jsonl',a.split,
        pathlib.Path(__file__).resolve(),src/'execute_local.py']
    hashes={str(f.resolve()):sha(f) for f in files if f.is_file()}
    config=json.loads((task/'participant/configs/bb_bytetrack_v1.json').read_text(encoding='utf-8'))
    for key,value in [('track_thresh',.6),('match_thresh',.8),('lost_buffer_frames',30)]:
        assert config[key]==value,(key,config)
    env=os.environ.copy(); env.update(PYTHONUTF8='1',PYTHONIOENCODING='utf-8',BB_TASK_ROOT=str(task),
        BB_ORT_THREADS=str(a.threads),BB_DETECTION_CACHE=str(out/'detections.jsonl'))
    with (out/'integrity_before.log').open('x',encoding='utf-8') as f:
        before=subprocess.run([sys.executable,str(task/'integrity.py'),'--verify'],stdout=f,stderr=subprocess.STDOUT,env=env)
    assert before.returncode==0,'Official integrity failed'
    protocol={'frozen_at':datetime.datetime.now().astimezone().isoformat(),
        'git_base':subprocess.check_output(['git','rev-parse','HEAD'],cwd=task,text=True).strip(),
        'solution':'participant.bb_bytetrack_v1.solution:Solution','config':config,'hashes_before':hashes,
        'scope':'Fixed 9 dev videos/5 games only; no training, holdout inference or parameter selection',
        'platform':'Windows ORT CPU4/PyAV; diagnostic standard metrics, not official score or GPU speed',
        'baseline':'Official IoU tracker replayed with identical captured detections; no full B0 speed measurement',
        'candidate_parity_requirement':'Cache replay predictions must be byte identical to full official C1 output',
        'metric_protocol':'Pinned TrackEval CLEAR/Identity, IoU .5, all frames, no ignore preprocessing; per-video identity mapping',
        'timing_note':'C1 full inference includes detection-cache observer; cache replay is not full inference speed',
        'videos':manifest['videos'],'expected_frames':6750}
    (out/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    cmd=[sys.executable,'-u',str(src/'execute_local.py'),'--input',str(a.input.resolve()),
        '--output',str(out/'output'),'--solution',protocol['solution'],'--decoder','cpu','--timeout-sec','7200']
    process={'command':cmd,'launcher_command':[sys.executable,*sys.argv], 'started_at':protocol['frozen_at']}
    with (out/'console.log').open('x',encoding='utf-8') as log:
        p=subprocess.Popen(cmd,cwd=task,stdout=log,stderr=subprocess.STDOUT,env=env)
        process['pid']=p.pid
        (out/'process.json').write_text(json.dumps(process,ensure_ascii=False,indent=2),encoding='utf-8')
        print('Candidate dev started PID',p.pid,flush=True)
        rc=p.wait()
    process.update(exit_code=rc,finished_at=datetime.datetime.now().astimezone().isoformat())
    (out/'process.json').write_text(json.dumps(process,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'integrity_after.log').open('x',encoding='utf-8') as log:
        check=subprocess.run([sys.executable,str(task/'integrity.py'),'--verify'],stdout=log,stderr=subprocess.STDOUT,env=env)
    changes=[f for f,h in hashes.items() if sha(pathlib.Path(f))!=h]
    verify={'files_changed_during_run':changes,'framework_integrity_exit':check.returncode}
    (out/'verification.json').write_text(json.dumps(verify,indent=2),encoding='utf-8')
    print('Candidate dev finished',rc,verify,flush=True)
    return rc or check.returncode or bool(changes)

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8'); raise SystemExit(main())
