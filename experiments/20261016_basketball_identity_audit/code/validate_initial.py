"""Measure official downloadable trainable initialization on original train-side calibration."""
import argparse, datetime, hashlib, importlib.metadata, json, os, pathlib, sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    try:
        os.environ['YOLO_CONFIG_DIR']=str(a.output/'ultralytics_settings')
        import torch,numpy as np,yaml
        from ultralytics import YOLO
        assert torch.__version__.split('+')[0]=='2.1.2' and np.__version__=='1.26.4'
        assert importlib.metadata.version('ultralytics')=='8.4.131'
        if a.device=='0': assert torch.cuda.is_available()
        torch.set_num_threads(4)
        assert a.initial.is_file()
        verify=json.loads((a.data/'verification.json').read_text(encoding='utf-8')); assert not verify['original_dev_and_holdout_used']
        data_yaml=a.data/a.data_file; descriptor=yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
        model=YOLO(str(a.initial))
        results=model.val(data=str(data_yaml),split='val',classes=[0],imgsz=960,batch=4,device=a.device,workers=0,
            rect=False,plots=False,save_json=False,project=str(a.output),name='val',exist_ok=False)
        out={'exit_code':0,'initial_path':str(a.initial),'initial_sha256':sha(a.initial),
            'data_frames_sha256':sha(a.data/'frames.jsonl'),'metrics':{k:float(v) for k,v in results.results_dict.items()},
            'data_yaml_sha256':sha(data_yaml),'data_class_count':len(descriptor['names']),
            'imgsz':960,'classes':[0],'rect':False,'device':a.device,'scope':'original6 training-side calibration games, no dev/holdout',
            'not_competition_tracking_score':True,'GPU':torch.cuda.get_device_name(0) if a.device=='0' else None,
            'torch':torch.__version__,'ultralytics':importlib.metadata.version('ultralytics')}
        (a.output/'initial_calibration.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8'); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat()
        (a.output/'process.json').write_text(json.dumps(proc,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['data','initial','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    ap.add_argument('--device',choices=['cpu','0'],default='0')
    ap.add_argument('--data-file',choices=['data.yaml','data_coco80.yaml'],default='data.yaml')
    main(ap.parse_args())
