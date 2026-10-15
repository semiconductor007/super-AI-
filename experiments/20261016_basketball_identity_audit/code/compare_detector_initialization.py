"""Compare official ONNX with downloadable trainable checkpoint on weights and fixed train-side images."""
import argparse,datetime,hashlib,importlib.metadata,json,os,pathlib,sys
import cv2,numpy as np,onnx,onnxruntime as ort,torch

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        assert torch.__version__=='2.1.2+cpu' and np.__version__=='1.26.4'
        assert importlib.metadata.version('ultralytics')=='8.4.131'
        assert sha(a.initial)=='9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef'
        assert sha(a.official)=='e64d60e76524a629adb0d222d03d132bf66c05440bd4251a02869d56dc05b3b4'
        os.environ['YOLO_CONFIG_DIR']=str(a.output/'ultralytics_settings')
        from ultralytics import YOLO
        sys.path.insert(0,str(a.task_root.resolve()))
        from participant.player_detector import PlayerDetector
        torch.set_num_threads(4); cv2.setNumThreads(1)
        model=YOLO(str(a.initial),task='detect').model.float().eval().cpu(); model.fuse(verbose=False)
        options=ort.SessionOptions(); options.intra_op_num_threads=4
        session=ort.InferenceSession(str(a.official),sess_options=options,providers=['CPUExecutionProvider'])
        decode_PT=PlayerDetector(lambda x:None,classes=[0]); decode_ONNX=PlayerDetector(lambda x:None,classes=[0])
        rows=[json.loads(s) for s in (a.data/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
        rows=[r for r in rows if r['subset']=='val']; assert len(rows)==277
        selected=[rows[i] for i in [0,100,200]]; cases=[]
        for r in selected:
            path=pathlib.Path(r['image']); assert sha(path)==r['image_sha256']
            rgb=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
            value,(scale,ox,oy)=decode_PT._letterbox(rgb)
            with torch.no_grad(): output=model(torch.from_numpy(value))
            observed=(output[0] if isinstance(output,(tuple,list)) else output).detach().numpy()
            expected=session.run(None,{session.get_inputs()[0].name:value})[0]
            assert observed.shape==expected.shape==(1,300,6)
            pt=decode_PT._decode(observed,scale,ox,oy,*rgb.shape[:2]); official=decode_ONNX._decode(expected,scale,ox,oy,*rgb.shape[:2])
            # Compare retained boxes under a permutation, rather than assuming TopK tie order is stable.
            equal=False; max_delta=None
            if len(pt)==len(official):
                if not len(pt): equal=True; max_delta=0.
                else:
                    same=np.isclose(pt[:,None,:],official[None,:,:],rtol=1e-4,atol=1e-3).all(2)
                    equal=bool(np.all(same.sum(0)==1) and np.all(same.sum(1)==1))
                    if equal: max_delta=float(np.max(np.abs(pt-official[same.argmax(1)])))
            cases.append({'video_id':r['video_id'],'frame_id':r['frame_id'],'PT_person_detections':len(pt),
                'official_person_detections':len(official),'raw_array_allclose':bool(np.allclose(observed,expected,rtol=1e-4,atol=1e-3)),
                'decoded_person_parity':equal,'max_decoded_abs_difference':max_delta})
        state={k:v.detach().numpy() for k,v in model.state_dict().items()}
        initializers={v.name:onnx.numpy_helper.to_array(v) for v in onnx.load(str(a.official)).graph.initializer}
        common=sorted(k for k in state if k in initializers and state[k].shape==initializers[k].shape)
        named={k:{'shape':list(state[k].shape),'exact':bool(np.array_equal(state[k],initializers[k])),
            'max_abs_difference':float(np.max(np.abs(state[k].astype(float)-initializers[k].astype(float))))} for k in common}
        report={'initial_sha256':sha(a.initial),'official_sha256':sha(a.official),'torch':torch.__version__,
            'ultralytics':importlib.metadata.version('ultralytics'),'PT_state_arrays':len(state),'official_initializer_arrays':len(initializers),
            'matching_named_arrays':len(common),'all_matching_names_exact':bool(named) and all(v['exact'] for v in named.values()),
            'PT_unmatched_state_names':sorted(set(state)-set(common)),
            'cases':cases,'scope':'3 fixed original train-side calibration images; no GT/dev/holdout or model training',
            'identity_claim':'Inspect coverage and numerical evidence; architecture/source similarity alone is insufficient'}
        save(a.output/'summary.json',report); save(a.output/'named_weights.json',named)
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True); proc['exit_code']=0
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['task-root','data','initial','official','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
