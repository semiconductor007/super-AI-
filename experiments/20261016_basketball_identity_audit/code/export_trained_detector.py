"""Export the completed D1 checkpoint and compare actual fixed image detections with Torch."""
import argparse,datetime,hashlib,importlib.metadata,json,os,pathlib,shutil,sys
import cv2,numpy as np,onnx,onnxruntime as ort,torch

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        assert torch.__version__=='2.1.2+cpu' and np.__version__=='1.26.4' and ort.__version__=='1.18.1'
        assert importlib.metadata.version('ultralytics')=='8.4.131'
        assert read(a.training/'process.json').get('exit_code')==0,'Finish training before export'
        protocol=read(a.training/'protocol.json'); checkpoint=read(a.training/'checkpoint.json')
        assert protocol['config']['epochs']==20 and protocol['config']['classes']==[0]
        assert protocol['model_class_count']==80 and not protocol['holdout_accessed']
        source=pathlib.Path(checkpoint['path']); assert sha(source)==checkpoint['sha256']
        target_PT=a.output/'player_d1.pt'; shutil.copyfile(source,target_PT)
        os.environ['YOLO_CONFIG_DIR']=str(a.output/'ultralytics_settings')
        from ultralytics import YOLO
        sys.path.insert(0,str(a.task_root.resolve()))
        from participant.player_detector import PlayerDetector
        torch.set_num_threads(4); cv2.setNumThreads(1)
        model=YOLO(str(target_PT)); assert len(model.names)==80
        model.model.float().eval().fuse(verbose=False)
        exported=pathlib.Path(model.export(format='onnx',imgsz=960,opset=13,batch=1,dynamic=False,
            simplify=False,device='cpu',half=False,nms=False,verbose=False))
        assert exported==a.output/'player_d1.onnx' and exported.is_file()
        graph=onnx.load(str(exported)); onnx.checker.check_model(graph)
        options=ort.SessionOptions(); options.intra_op_num_threads=4
        session=ort.InferenceSession(str(exported),sess_options=options,providers=['CPUExecutionProvider'])
        rows=[json.loads(s) for s in (a.data/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
        rows=[r for r in rows if r['subset']=='val']; assert len(rows)==277
        decoder=PlayerDetector(lambda x:None,classes=[0]); other=PlayerDetector(lambda x:None,classes=[0]); cases=[]
        for index in [0,100,200]:
            r=rows[index]; path=pathlib.Path(r['image']); assert sha(path)==r['image_sha256']
            rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            value,(scale,ox,oy)=decoder._letterbox(rgb)
            with torch.no_grad(): predicted=model.model(torch.from_numpy(value))
            predicted=(predicted[0] if isinstance(predicted,(tuple,list)) else predicted).detach().numpy()
            actual=session.run(None,{session.get_inputs()[0].name:value})[0]
            assert actual.shape==predicted.shape==(1,300,6)
            left=decoder._decode(predicted,scale,ox,oy,*rgb.shape[:2]); right=other._decode(actual,scale,ox,oy,*rgb.shape[:2])
            assert len(left)==len(right)
            pairs=np.isclose(left[:,None,:],right[None,:,:],rtol=1e-4,atol=1e-3).all(2)
            assert np.all(pairs.sum(0)==1) and np.all(pairs.sum(1)==1),'PT/ONNX decoded boxes differ'
            cases.append({'video_id':r['video_id'],'frame_id':r['frame_id'],'detections':len(left),
                'raw_allclose':bool(np.allclose(actual,predicted,rtol=1e-4,atol=1e-3)),
                'max_decoded_abs_difference':float(np.max(np.abs(left-right[pairs.argmax(1)]))) if len(left) else 0})
        save(a.output/'export_report.json',{'checkpoint_sha256':sha(source),'onnx_sha256':sha(exported),
            'initial_sha256':protocol['initial_sha256'],'data_frames_sha256':protocol['data_frames_sha256'],
            'training_protocol_sha256':sha(a.training/'protocol.json'),'completed_epochs':20,'our_training_runs':1,
            'training_execution_attempts':checkpoint.get('execution_attempts',1),
            'resumed_from_completed_epochs':protocol.get('resumed_completed_epochs',0),
            'class_count':80,'classes':[0],'input':[1,3,960,960],'output':[1,300,6],'opset':13,
            'cases':cases,'dev_or_holdout_accessed':False,'Torch':torch.__version__,'ORT':ort.__version__,
            'not_yet_MOT_validated':True})
        proc['exit_code']=0
        print('D1 export/checker/fixed3-image decoded parity PASS',flush=True)
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['training','task-root','data','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
