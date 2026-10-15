"""Same frozen R1 algorithm, isolated ORT FTZ execution variant; retain ordinary run."""
import argparse, datetime, hashlib, json, pathlib, sys
import numpy as np, onnxruntime as ort
import run_reid

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main(a):
    sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_reid_v1 import embedder
    base=embedder.Embedder
    class FTZEmbedder(base):
        def __init__(self,path,threads=None):
            options=ort.SessionOptions()
            if threads is not None: options.intra_op_num_threads=threads
            options.add_session_config_entry('session.set_denormal_as_zero','1')
            self.session=ort.InferenceSession(str(path),sess_options=options,providers=['CPUExecutionProvider'])
            self.mean=np.asarray([.485,.456,.406],np.float32).reshape(1,3,1,1)
            self.std=np.asarray([.229,.224,.225],np.float32).reshape(1,3,1,1)
    embedder.Embedder=FTZEmbedder
    own=pathlib.Path(__file__).resolve(); own_hash=sha(own)
    extra={'wrapper':str(own),'wrapper_sha256':own_hash,'ORT':ort.__version__,
        'session.set_denormal_as_zero':'1','scope':'Execution variant only, all R1 associations/weights unchanged',
        'evidence':str(a.benchmark.resolve()),'benchmark_parity_sha256':sha(a.benchmark/'parity.json'),
        'ordinary_execution_run':str(a.ordinary.resolve()),'ordinary_run_must_not_be_claimed_finished_without_process_evidence':True,
        'started_at':datetime.datetime.now().astimezone().isoformat()}
    assert all(r['max_unit_abs_difference']==0 for r in json.loads((a.benchmark/'parity.json').read_text()).values())
    try:
        run_reid.main(a)
        assert sha(own)==own_hash
        extra['exit_code']=0
    except BaseException:
        extra['exit_code']=1
        raise
    finally:
        extra['finished_at']=datetime.datetime.now().astimezone().isoformat()
        if a.output.is_dir(): (a.output/'execution_variant.json').write_text(json.dumps(extra,ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['task-root','input','cache','reference','prior','model','retrieval','protocol','trackeval','output','benchmark','ordinary']:
        p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
