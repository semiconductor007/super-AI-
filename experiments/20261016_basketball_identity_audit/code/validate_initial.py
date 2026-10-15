"""Measure official downloadable trainable initialization on original train-side calibration."""
import argparse, datetime, hashlib, importlib.metadata, json, os, pathlib, sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    try:
        import torch,numpy as np
        from ultralytics import YOLO
        assert torch.__version__.split('+')[0]=='2.1.2' and np.__version__=='1.26.4'
        assert importlib.metadata.version('ultralytics')=='8.4.131' and torch.cuda.is_available()
        assert a.initial.is_file()
        verify=json.loads((a.data/'verification.json').read_text(encoding='utf-8')); assert not verify['original_dev_and_holdout_used']
        model=YOLO(str(a.initial))
        results=model.val(data=str(a.data/'data.yaml'),split='val',classes=[0],imgsz=960,batch=4,device=0,workers=0,
            plots=False,save_json=False,project=str(a.output),name='val',exist_ok=False)
        out={'exit_code':0,'initial_path':str(a.initial),'initial_sha256':sha(a.initial),
            'data_frames_sha256':sha(a.data/'frames.jsonl'),'metrics':{k:float(v) for k,v in results.results_dict.items()},
            'imgsz':960,'classes':[0],'scope':'original6 training-side calibration games, no dev/holdout',
            'not_competition_tracking_score':True,'GPU':torch.cuda.get_device_name(0)}
        (a.output/'initial_calibration.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat()
        (a.output/'process.json').write_text(json.dumps(proc,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['data','initial','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
