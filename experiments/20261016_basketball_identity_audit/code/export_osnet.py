"""Export author's unmodified OSNet checkpoint; only classifier omitted at inference."""
import argparse, datetime, hashlib, importlib.util, json, os, pathlib, sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        import numpy as np,torch,onnx,onnxruntime as ort
        assert torch.__version__.split('+')[0]=='2.1.2' and np.__version__=='1.26.4' and ort.__version__=='1.18.1'
        assert sha(a.checkpoint)=='6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99'
        torch.set_num_threads(4); torch.manual_seed(20261016)
        spec=importlib.util.spec_from_file_location('author_osnet',a.source); author=importlib.util.module_from_spec(spec); spec.loader.exec_module(author)
        checkpoint=torch.load(str(a.checkpoint),map_location='cpu',weights_only=True)
        weights=checkpoint.get('state_dict',checkpoint); weights={k.removeprefix('module.'):v for k,v in weights.items()}
        assert 'classifier.weight' in weights; classes=weights['classifier.weight'].shape[0]
        model=author.osnet_x0_25(num_classes=classes,pretrained=False); model.load_state_dict(weights,strict=True); model.eval()
        example=torch.randn(2,3,256,128); target=a.output/'osnet_x0_25_msmt17.onnx'
        with torch.no_grad():
            expected=model(example).numpy()
            torch.onnx.export(model,example,str(target),input_names=['images'],output_names=['embedding'],opset_version=13,
                dynamic_axes={'images':{0:'batch'},'embedding':{0:'batch'}},do_constant_folding=True)
        graph=onnx.load(str(target)); onnx.checker.check_model(graph)
        options=ort.SessionOptions(); options.intra_op_num_threads=4; session=ort.InferenceSession(str(target),sess_options=options,providers=['CPUExecutionProvider'])
        observed=session.run(None,{'images':example.numpy()})[0]; delta=float(np.max(np.abs(observed-expected)))
        unit=lambda x:x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)
        cosine=float(np.max(np.abs(unit(observed)-unit(expected))))
        assert np.allclose(observed,expected,rtol=1e-4,atol=1e-4),(delta,cosine)
        assert session.run(None,{'images':example[:1].numpy()})[0].shape==(1,512)
        save(a.output/'export_report.json',{'source_commit':a.source.with_name('commit.txt').read_text().strip(),
            'source_sha256':sha(a.source),'checkpoint_sha256':sha(a.checkpoint),'onnx_sha256':sha(target),
            'torch_version':torch.__version__,'ORT_version':ort.__version__,'input':[None,3,256,128],'output':[None,512],
            'source_training_dataset':'MSMT17 train split, author same-domain model, numclasses'+str(classes),
            'our_training_runs':0,'source_model_strict_loaded':True,'max_abs_raw_diff':delta,'max_abs_unit_diff':cosine,
            'batch1_and_batch2':True,'dev_or_holdout_accessed':False,'no_claim_sports_domain_success':True})
        print('export OSNet strict load, batch parity PASS',delta,cosine,flush=True); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['source','checkpoint','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
