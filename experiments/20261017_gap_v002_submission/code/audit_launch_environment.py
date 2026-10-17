"""Prepared only: bounded environment/import matrix. No install, inference, or submission.

Run after reading server AGENTS/STATUS and checking active tasks. Supply a NEW
--output directory. This probes the source instance, not the exported tar image.
"""
import argparse, datetime, hashlib, json, os, subprocess
from pathlib import Path

PROBE = r'''
import importlib,json,sys,traceback,ctypes
from pathlib import Path
sys.dont_write_bytecode=True
result={'executable':sys.executable,'imports':{},'libraries':{}}
for name in ('numpy','cv2','scipy','av','torch','torchvision','tensorrt','onnxruntime'):
 try:
  m=importlib.import_module(name)
  result['imports'][name]={'ok':True,'version':getattr(m,'__version__',None),'file':getattr(m,'__file__',None)}
 except BaseException as e: result['imports'][name]={'ok':False,'error':repr(e)}
for name in ('libcudnn.so.8','libcublas.so.11','libnvcuvid.so.1'):
 try:ctypes.CDLL(name);result['libraries'][name]={'loadable':True}
 except OSError as e:result['libraries'][name]={'loadable':False,'error':str(e)}
try:
 sys.path.insert(0,'/participant/pingpang')
 from run import load_solution
 s=load_solution('participant.solution:Solution')
 from participant.z_auto_v001.models import dependencies
 dependencies()
 import segformer_plusplus.build_model
 result['default_entry']={'ok':True,'class':type(s).__module__+'.'+type(s).__name__}
except BaseException as e:result['default_entry']={'ok':False,'error':repr(e),'traceback':traceback.format_exc()}
print(json.dumps(result))
'''

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);a=ap.parse_args()
    out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    state={'started_at':datetime.datetime.now().astimezone().isoformat(),
           'scope':'source instance only; official startup command and exported image remain unverified',
           'gpu_inference_runs':0,'profiles':[]}
    root=Path('/participant'); wrapper=Path('/opt/gap_v002_20261016')
    state['participant']={'exists':root.exists(),'is_symlink':root.is_symlink(),'resolved':str(root.resolve())}
    manifest=wrapper/'PACKAGE_MANIFEST.json'
    if manifest.exists():
        results=[]
        for name,entry in json.loads(manifest.read_text())['files'].items():
            p=root/Path(name).relative_to('participant') if name.startswith('participant/') else wrapper/name
            digest=hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None
            results.append({'path':str(p),'exists':p.is_file(),'matches':digest==entry['sha256'],'sha256':digest})
        state['payload']=results
    base={'HOME':'/root','PATH':'/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin','LANG':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1'}
    conda='/opt/conda/envs/conda_env/bin/python3'
    profiles=[('shell_python','python3',os.environ.copy()),('clean_system_python','python3',base),
              ('clean_conda_without_ld',conda,base),
              ('clean_conda_official_ld',conda,dict(base,LD_LIBRARY_PATH='/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'))]
    for label,python,env in profiles:
        try:
            p=subprocess.run([python,'-I','-c',PROBE],env=env,cwd='/',capture_output=True,text=True,timeout=90)
            (out/(label+'.stdout.log')).write_text(p.stdout);(out/(label+'.stderr.log')).write_text(p.stderr)
            state['profiles'].append({'label':label,'executable_argument':python,'exit_code':p.returncode})
        except Exception as e:state['profiles'].append({'label':label,'error':repr(e)})
    state['finished_at']=datetime.datetime.now().astimezone().isoformat()
    (out/'result.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps({'profiles':state['profiles'],'output':str(out)}))
if __name__=='__main__':main()
