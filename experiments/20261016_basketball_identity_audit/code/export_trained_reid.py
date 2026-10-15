"""Export completed fixed training checkpoint; validate provenance and Torch/ORT batch parity."""
import argparse, datetime, hashlib, importlib.util, json, os, pathlib, sys
import numpy as np,torch,onnx,onnxruntime as ort

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        assert torch.__version__.split('+')[0]=='2.1.2' and np.__version__=='1.26.4' and ort.__version__=='1.18.1'
        assert read(a.training/'process.json').get('exit_code')==0,'Training must finish successfully before export'
        protocol=read(a.training/'protocol.json'); checkpoint=read(a.training/'checkpoint.json')
        assert not protocol['uses_original_dev_or_holdout'] and checkpoint['completed_epochs']==20
        assert sha(a.source)==protocol['source_sha256']
        path=pathlib.Path(checkpoint['path']); assert sha(path)==checkpoint['sha256']
        torch.set_num_threads(4); torch.manual_seed(20261016)
        spec=importlib.util.spec_from_file_location('author_osnet',a.source); author=importlib.util.module_from_spec(spec); spec.loader.exec_module(author)
        state=torch.load(str(path),map_location='cpu',weights_only=True); weights=state['state_dict']
        assert state['epoch']==checkpoint['best_epoch']
        model=author.osnet_x0_25(num_classes=weights['classifier.weight'].shape[0],pretrained=False); model.load_state_dict(weights,strict=True); model.eval()
        example=torch.randn(2,3,256,128); target=a.output/'osnet_x0_25_basketball.onnx'
        with torch.no_grad():
            expected=model(example).numpy()
            torch.onnx.export(model,example,str(target),input_names=['images'],output_names=['embedding'],opset_version=13,
                dynamic_axes={'images':{0:'batch'},'embedding':{0:'batch'}},do_constant_folding=True)
        graph=onnx.load(str(target)); onnx.checker.check_model(graph)
        options=ort.SessionOptions(); options.intra_op_num_threads=4; options.add_session_config_entry('session.set_denormal_as_zero','1')
        session=ort.InferenceSession(str(target),sess_options=options,providers=['CPUExecutionProvider'])
        observed=session.run(None,{'images':example.numpy()})[0]
        assert observed.shape==(2,512) and np.allclose(observed,expected,rtol=1e-4,atol=1e-4)
        assert session.run(None,{'images':example[:1].numpy()})[0].shape==(1,512)
        unit=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        report={'source_sha256':sha(a.source),'checkpoint_sha256':sha(path),'onnx_sha256':sha(target),
            'training_protocol':str(a.training/'protocol.json'),'training_protocol_sha256':sha(a.training/'protocol.json'),
            'our_training_runs':1,'completed_epochs':20,'selected_epoch':checkpoint['best_epoch'],
            'source_training_dataset':'author MSMT17 initialization; fixed original18 fit games, original6 calibration games; video-local identities',
            'source_model_strict_loaded':True,'torch_version':torch.__version__,'ORT_version':ort.__version__,
            'input':[None,3,256,128],'output':[None,512],'batch1_and_batch2':True,
            'max_abs_raw_diff':float(np.max(np.abs(observed-expected))),
            'max_abs_unit_diff':float(np.max(np.abs(unit(observed)-unit(expected)))),
            'dev_or_holdout_accessed':False,'CPU_execution':'FTZ1/4threads; actual GPU inference not certified',
            'baseline_calibration_mAP':checkpoint['baseline_mAP'],'selected_calibration_mAP':checkpoint['best_mAP']}
        save(a.output/'export_report.json',report); proc['exit_code']=0
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['source','training','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
