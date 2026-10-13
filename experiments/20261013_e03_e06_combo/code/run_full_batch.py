"""Persistent three-arm original-runner batch in the frozen private snapshot."""
import argparse,hashlib,json,os,shutil,subprocess,sys,zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

EXP=Path(__file__).resolve().parents[1]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
now=lambda:datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    root=a.workspace.resolve();assert EXP.is_relative_to(root/'experiments')
    assert Path(a.run_id).name==a.run_id and a.run_id not in ('.','..')
    run=EXP/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    status=dict(status='running',started_at=now(),pid=os.getpid(),exit_code=None,training_runs=0,
                full_inference_runs_completed=0,shared_default_changed=False)
    dump(run/'batch_status.json',status);(run/'pid.txt').write_text(str(os.getpid())+'\n')
    try:
        with (run/'batch.log').open('w',encoding='utf-8',buffering=1) as log:
            def execute(command,cwd=None,env=None):
                log.write(json.dumps(dict(started_at=now(),command=command))+'\n');log.flush()
                rc=subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,cwd=cwd or root,env=env).returncode
                if rc:raise RuntimeError(f'Exit {rc}: {command}')
            for command in [['nvidia-smi','-L']]+[[sys.executable,str(root/f'participant/{t}/{p}')] for t in ('pingpang','basketball') for p in ('integrity.py','scripts/check_env.py')]:
                if command[-1].endswith('integrity.py'):command.append('--verify')
                execute(command)
            v=EXP/'versions/v001';lock=load(v/'source_manifest.json');official=load(v/'official_sources.json')
            assert sha(EXP/'protocol.json')==lock['protocol_sha256']
            archive=root/'participant.zip';assert sha(archive)==official['archive_sha256']
            with zipfile.ZipFile(archive) as z:
                for item in official['small_files']:
                    rel=item['path'];p=v/rel;raw=z.read(rel)
                    assert hashlib.sha256(raw).hexdigest()==item['sha256']
                    if p.exists():assert p.read_bytes()==raw,rel
                    else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
            for rel,h in lock['sources'].items():assert sha(v/rel)==h,rel
            paths={
                'ball':('participant/pingpang/participant/weights/ball.onnx','a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'),
                'table':('participant/pingpang/participant/weights/table_contact/table_epoch4.pth','484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f')}
            links={}
            for k,(rel,h) in paths.items():
                source=(root/rel).resolve(strict=True);assert source.is_relative_to(root) and sha(source)==h
                target=v/('participant/pingpang/participant/weights/ball.onnx' if k=='ball' else 'participant/pingpang/participant/weights/e06/table_epoch4.pth')
                target.parent.mkdir(parents=True,exist_ok=True)
                if not target.exists():target.symlink_to(source)
                assert sha(target)==h;links[k]=dict(source=str(source),target=str(target),sha256=h)
            public=root/'participant/pingpang/public_data';inputs=load(EXP/'server_input_manifest.json')['files']
            for rel,h in inputs.items():assert sha(public/rel)==h,rel
            task=v/'participant/pingpang';env=os.environ.copy();env['PYTHONPATH']=str(task)
            env.pop('SOLUTION',None)
            for t in ('pingpang','basketball'):execute([sys.executable,str(v/f'participant/{t}/integrity.py'),'--verify'],env=env)
            # Copy the same verified original TensorRT engine into each arm's
            # private cache, if available; never modify the old engine/cache.
            seed=root/'experiments/20261013_e06_official_trial/runs/full_v002/B0/trt_cache'
            engines=list(seed.rglob('*.engine')) if seed.exists() else []
            seed_engine=None
            if len(engines)==1 and sha(engines[0])=='309e487eac030de0ff78ad8196f9c89414a8481c4345667d140f908c1b52cf66':seed_engine=engines[0]
            dump(run/'hydration_receipt.json',dict(private_version=str(v),weights=links,public_input=str(public),
                input_files=inputs,version_manifest_sha256=sha(v/'source_manifest.json'),
                seed_engine=str(seed_engine) if seed_engine else None,seed_engine_sha256=sha(seed_engine) if seed_engine else None,
                controller_sha256=sha(Path(__file__)),protocol_full_sha256=sha(EXP/'protocol_full.json'),shared_default_changed=False))
            expected={m['video_id']:m['n_frames'] for m in load(public/'manifest.json')['videos']}
            arms=[('B0','participant.solution:Solution'),('E06_v001','participant.e06_v001.solution:Solution'),
                  ('Combo_v001','participant.e03_e06_v001.solution:Solution')]
            for arm,module in arms:
                folder=run/arm;folder.mkdir()
                if seed_engine:
                    target=folder/'trt_cache'/seed_engine.relative_to(seed);target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(seed_engine,target)
                    assert sha(target)==sha(seed_engine)
                execute([sys.executable,'-c',f'import importlib.util; from pathlib import Path; p=Path(importlib.util.find_spec("{module.split(":")[0]}").origin).resolve(); assert p.is_relative_to(Path("{task}/participant").resolve()); print(p)'],env=env)
                command=[sys.executable,str(task/'run.py'),'--input',str(public),'--output',str(folder),'--solution',module,'--decoder','gpu','--timeout-sec','7200']
                execute(command,cwd=task,env=env)
                result=load(folder/'run_status.json')
                done={m['video_id']:m['frames'] for m in result['videos'] if m['status']=='ok'}
                assert result['status']=='ok' and result['validation']['n_errors']==0 and done==expected and len(result['videos'])==len(expected)
                dump(folder/'invocation_receipt.json',dict(module=module,command=command,exit_code=0,source_manifest_sha256=sha(v/'source_manifest.json'),
                    solution_sha256=sha(task/(module.split(':')[0].replace('.','/')+'.py')),
                    predictions_sha256=sha(folder/'predictions.jsonl'),run_status_sha256=sha(folder/'run_status.json')))
                status['full_inference_runs_completed']+=1;dump(run/'batch_status.json',status)
            status.update(status='ok',finished_at=now(),exit_code=0)
    except Exception as e:
        status.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}')
        raise
    finally:
        dump(run/'batch_status.json',status);(run/'exit_code.txt').write_text(str(status['exit_code'])+'\n')

if __name__=='__main__':main()
