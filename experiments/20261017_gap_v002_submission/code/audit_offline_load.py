"""Read-only frozen-payload CPU startup probe; does not emulate official GPU launch."""
import argparse, hashlib, json, os, sys, traceback
from contextlib import nullcontext
from pathlib import Path

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--payload',required=True); ap.add_argument('--output',required=True)
    ap.add_argument('--extra-dependencies',required=True)
    a=ap.parse_args(); payload=Path(a.payload).resolve(); out=Path(a.output).resolve()
    out.mkdir(parents=True,exist_ok=False)
    state={'status':'running','scope':'Windows CPU; not Linux/CUDA or exported competition.tar',
           'network_attempts':[],'stages':[],'model_forwards':0}
    def save(): (out/'result.json').write_text(json.dumps(state,ensure_ascii=False,indent=2),encoding='utf8')
    def audit(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.gethostbyname'):
            state['network_attempts'].append(event)
            raise RuntimeError('Network disabled for offline probe: '+event)
    sys.dont_write_bytecode=True; sys.addaudithook(audit)
    try:
        manifest=json.loads((payload/'PACKAGE_MANIFEST.json').read_text(encoding='utf8'))['files']
        for name,entry in manifest.items():
            p=payload/name
            assert hashlib.sha256(p.read_bytes()).hexdigest()==entry['sha256'],name
        state['verified_payload_files']=len(manifest); save()
        cache=out/'empty_cache';cache.mkdir()
        with nullcontext(str(cache)) as temp:
            os.chdir(temp)
            for name in ('HOME','USERPROFILE','TORCH_HOME','HF_HOME','XDG_CACHE_HOME'):
                os.environ[name]=temp
            os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
            sys.path.insert(0,str(payload/'participant/pingpang'))
            sys.path.append(a.extra_dependencies)
            import torch,numpy as np,cv2
            torch.set_num_threads(2); cv2.setNumThreads(1)
            state['versions']={'torch':torch.__version__,'numpy':np.__version__,'cv2':cv2.__version__}
            from run import load_solution
            solution=load_solution('participant.solution:Solution')
            state['stages'].append('default_solution_constructed');save()
            from participant.e06_v001.table import TableLocator
            table=TableLocator(payload/'participant/pingpang/participant/weights/e06/table_epoch4.pth','cpu')
            state['stages'].append('e06_checkpoint_loaded_cpu');save()
            del table
            from participant.z_auto_v001.models import TableModel,ZModel
            table=TableModel('cpu');state['stages'].append('table_keypoint_checkpoint_loaded_cpu');save()
            result=table.infer_reference(np.zeros((1080,1920,3),dtype=np.uint8))
            state['model_forwards']+=1;state['blank_table_quality']=result['geometry']
            state['stages'].append('blank_table_forward_completed');save();del table
            z=ZModel('cpu');state['stages'].append('z_checkpoint_loaded_cpu');save()
            values=z.predict([{'xy':[[950+i,500+i] for i in range(5)],'times':np.arange(5)/25}],
                             np.tile([960.,540.],(13,1)),np.ones(13),1920,1080)
            assert len(values)==1 and values[0].shape==(5,3) and np.isfinite(values[0]).all()
            state['model_forwards']+=1;state['stages'].append('synthetic_z_forward_completed')
        state['status']='ok';state['exit_code']=0
    except BaseException as e:
        state.update(status='failed',exit_code=1,error=repr(e),traceback=traceback.format_exc())
    finally: save()
    print(json.dumps({k:v for k,v in state.items() if k!='traceback'},ensure_ascii=False,indent=2))
    return state['exit_code']
if __name__=='__main__':raise SystemExit(main())
