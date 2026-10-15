"""Check isolated local GPU training, and separately report official deployment contract gaps."""
import argparse, datetime, importlib.metadata, json, os, pathlib, subprocess, sys

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    report={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),
        'command':[sys.executable,*sys.argv],'prefix':sys.prefix,'purpose':'local training, not official deployment certification'}
    try:
        import numpy as np,torch,torchvision
        from torchvision.ops import nms
        assert torch.__version__=='2.1.2+cu118' and torchvision.__version__=='0.16.2+cu118'
        assert np.__version__=='1.26.4' and torch.cuda.is_available()
        assert pathlib.Path(sys.prefix).resolve()==(a.root/'.venv_training').resolve()
        torch.set_num_threads(4); torch.manual_seed(20261016)
        x=torch.ones(16,16,device='cuda'); assert torch.equal(x@x,torch.full((16,16),16.,device='cuda'))
        layer=torch.nn.Conv2d(3,8,3,padding=1).eval(); image=torch.randn(2,3,32,32)
        with torch.no_grad(): expected=layer(image); actual=layer.cuda()(image.cuda()).cpu()
        assert torch.allclose(expected,actual,rtol=1e-4,atol=1e-4)
        boxes=torch.tensor([[0,0,10,10],[0,0,10,10],[20,20,30,30]],dtype=torch.float32,device='cuda')
        scores=torch.tensor([.9,.8,.7],device='cuda'); assert nms(boxes,scores,.5).tolist()==[0,2]
        report.update(training_GPU_checks_passed=True,GPU=torch.cuda.get_device_name(0),CUDA=torch.version.cuda,
            cudnn=torch.backends.cudnn.version(),conv_CPU_GPU_max_abs_difference=float((expected-actual).abs().max()),
            torchvision_CUDA_NMS=True,versions={n:importlib.metadata.version(n) for n in ['torch','torchvision','numpy','Pillow','onnx','onnxruntime']})
        official={}
        for task in ['basketball','pingpang']:
            directory=a.worktree/'participant'/task
            integrity=subprocess.run([sys.executable,str(directory/'integrity.py'),'--verify'],capture_output=True,text=True,encoding='utf-8')
            assert integrity.returncode==0,integrity.stdout+integrity.stderr
            contract=subprocess.run([sys.executable,str(directory/'scripts/check_env.py')],capture_output=True,text=True,encoding='utf-8')
            (a.output/(task+'_check_env.txt')).write_text(contract.stdout+contract.stderr,encoding='utf-8')
            official[task]={'integrity_exit_code':integrity.returncode,'integrity':integrity.stdout.strip(),
                'check_env_exit_code':contract.returncode,'contract_passed':contract.returncode==0}
        report['official_contract']=official
        report['deployment_ready']=all(v['contract_passed'] for v in official.values())
        report['training_scope_boundary']='Local dedicated Torch training does not use TensorRT, ORT CUDA or GPU video decoding. Missing deployment checks must be resolved before claiming official full-pipeline validation.'
        (a.output/'pip_freeze.txt').write_text(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True),encoding='utf-8')
        report['exit_code']=0
    except BaseException:
        report['exit_code']=1; raise
    finally:
        report['finished_at']=datetime.datetime.now().astimezone().isoformat()
        (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['root','worktree','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
