"""Fixed GPU detector pilot; train-only calibration selects checkpoint, no hidden/dev fit."""
import argparse, datetime, hashlib, importlib.metadata, json, os, pathlib, sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        os.environ['YOLO_CONFIG_DIR']=str(a.output/'ultralytics_settings')
        import torch, numpy as np,yaml
        from ultralytics import YOLO
        assert torch.__version__.split('+')[0]=='2.1.2' and np.__version__=='1.26.4'
        assert importlib.metadata.version('ultralytics')=='8.4.131'
        assert torch.cuda.is_available(),'GPU unavailable; do not silently start long CPU training'
        data=json.loads((a.data/'verification.json').read_text(encoding='utf-8'))
        assert not data['original_dev_and_holdout_used'] and data['empty_GT_frames_excluded']
        # No automatic checkpoint download: initialization must be acquired/hashed before training.
        assert a.initial.is_file() and a.initial.suffix=='.pt'
        calibration=json.loads(a.initial_calibration.read_text(encoding='utf-8'))
        assert calibration['exit_code']==0 and calibration['initial_sha256']==sha(a.initial)
        assert calibration['data_frames_sha256']==sha(a.data/'frames.jsonl')
        # Preserve all pretrained classification widths, not only the final person row.
        data_yaml=a.data/'data_coco80.yaml'
        original=yaml.safe_load((a.data/'data.yaml').read_text(encoding='utf-8'))
        descriptor=yaml.safe_load(data_yaml.read_text(encoding='utf-8'))
        assert descriptor['nc']==80 and len(descriptor['names'])==80 and descriptor['names'][0]=='person'
        assert all(descriptor[k]==original[k] for k in ['path','train','val'])
        assert calibration['data_yaml_sha256']==sha(data_yaml)
        config={'data':str(data_yaml),'epochs':20,'imgsz':960,'batch':a.batch,'device':0,'workers':0,
            'classes':[0],'single_cls':False,
            'optimizer':'SGD','lr0':.001,'lrf':.1,'momentum':.937,'weight_decay':.0005,'warmup_epochs':1,
            'seed':20261016,'deterministic':True,'patience':20,'mosaic':0.,'mixup':0.,'copy_paste':0.,
            'degrees':0.,'translate':.05,'scale':.2,'fliplr':.5,'hsv_h':.015,'hsv_s':.4,'hsv_v':.2,
            'amp':True,'rect':False,'plots':False,'save':True,'val':True,'project':str(a.output),'name':'fit','exist_ok':False}
        protocol={'config':config,'initial_weights':str(a.initial.resolve()),'initial_sha256':sha(a.initial),
            'data_verification_sha256':sha(a.data/'verification.json'),'data_frames_sha256':sha(a.data/'frames.jsonl'),
            'data_yaml_sha256':sha(data_yaml),'model_class_count':80,
            'checkpoint':'best.pt by original6 train-side calibration detection fitness, NOT dev or MOT score',
            'original_OFFICIAL_ONNX_identity':'204/204 fused arrays correspond; max diff1.91e-6, fixed3-image output numerical parity; not file byte identity',
            'versions':{n:importlib.metadata.version(n) for n in ['torch','torchvision','ultralytics','numpy']},
            'GPU':torch.cuda.get_device_name(0),'fit_runs':1,'seed':20261016,'original_dev_used_for_training':False,'holdout_accessed':False,
            'precondition':'Compare initialization on same calibration subset before interpreting fine-tune gain; A tracking fixed after ONNX export.'}
        save(a.output/'protocol.json',protocol)
        model=YOLO(str(a.initial)); assert len(model.names)==80
        model.train(**config); assert len(model.names)==80
        best=a.output/'fit/weights/best.pt'; assert best.is_file()
        save(a.output/'checkpoint.json',{'path':str(best),'sha256':sha(best),'actual_epochs_record':str(a.output/'fit/results.csv'),
            'selection':protocol['checkpoint'],'not_yet_ONNX_or_MOT_validated':True})
        proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['data','initial','initial-calibration','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    ap.add_argument('--batch',type=int,default=4,choices=[1,2,4]); main(ap.parse_args())
