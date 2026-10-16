"""Frozen six-run complete comparison; run only after user-authorized power-on."""
import argparse
import hashlib
import importlib
import json
import os
import statistics
import subprocess
import sys
import time
import types
from datetime import datetime,timezone,timedelta
from pathlib import Path

sys.dont_write_bytecode=True
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--run-id',required=True);ap.add_argument('--trt-cache',type=Path,required=True)
    ap.add_argument('--plan',action='store_true');ap.add_argument('--profile-only',action='store_true');a=ap.parse_args()
    w=a.workspace.resolve();e=w/'experiments/20261016_gap_speed';r=e/'runs'/a.run_id
    if a.profile_only:
        assert r.is_dir() and not (r/'same_input_and_heat.json').exists()
        profile(e,w,r);return
    arms=[('Base_A','baseline'),('V1_A','v001'),('V2_A','v002'),('V2_B','v002'),('V1_B','v001'),('Base_B','baseline')]
    if a.plan:
        print(json.dumps(dict(arms=arms,training=0,table_profile_forwards=47,
            input=str(w/'participant/pingpang/public_data'),shared_TRT=str(a.trt_cache)),indent=2));return
    r.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),pid=os.getpid(),active_pid=None,completed=0)
    dump(r/'batch_status.json',state)
    def call(args,log,cwd=None,env=None):
        with log.open('x',encoding='utf-8') as output:
            p=subprocess.Popen(args,stdout=output,stderr=subprocess.STDOUT,cwd=cwd,env=env)
            state['active_pid']=p.pid;dump(r/'batch_status.json',state);rc=p.wait()
        state['active_pid']=None;dump(r/'batch_status.json',state)
        log.with_suffix('.exit_code.txt').write_text(str(rc)+'\n',encoding='utf-8')
        if rc:raise RuntimeError(f'{log.name} failed: {rc}')
    try:
        # Resource inspection precedes any model forward. Preserve all evidence.
        for label,args in [
            ('gpu_list',['nvidia-smi','-L']),
            ('gpu_processes',['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader']),
            ('processes',['ps','-eo','pid,ppid,lstart,comm'])]:
            call(args,r/(label+'.log'))
        if (r/'gpu_processes.log').read_text().strip():
            raise RuntimeError('Existing GPU compute tasks; inspect before starting this batch')
        for task in ['pingpang','basketball']:
            call([sys.executable,str(w/'participant'/task/'integrity.py'),'--verify'],r/f'{task}_integrity.log',w/'participant')
            call([sys.executable,str(w/'participant'/task/'scripts/check_env.py')],r/f'{task}_environment.log',w/'participant')
        state['cpu_affinity']=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None
        state['cpu_count']=os.cpu_count();dump(r/'batch_status.json',state)
        from inspect_cpu_capacity import inspect
        capacity=inspect();dump(r/'cpu_capacity.json',capacity)
        assert capacity['quota_verified'] and capacity['effective_cpu_budget']>=16,'Inspect CPU budget before fixed 16-worker trial'
        # No automatic concurrency retuning: CPU quota/team task review is required.
        from hydrate import hydrate
        for version in ['baseline','v001','v002']:
            hydrate(w,e,version)
            v=e/'versions'/version;lock=read(v/'source_manifest.json')
            for rel,h in lock['sources'].items():assert sha(v/rel)==h,rel
        data=w/'participant/pingpang/public_data'
        for rel,h in read(e/'analysis/input_manifest.json')['files'].items():assert sha(data/rel)==h,rel
        cache=a.trt_cache.resolve(strict=True)
        before={p.relative_to(cache).as_posix():sha(p) for p in cache.rglob('*.engine')}
        assert before,'Provide an existing warm TensorRT cache, not an empty directory'
        dump(r/'engine_hashes_before.json',before)
        # All requested real GPU table heats go to both decoders. This is a
        # correctness gate outside the complete-inference FPS measurement.
        call([sys.executable,str(Path(__file__).resolve()),'--workspace',str(w),'--run-id',a.run_id,
              '--trt-cache',str(cache),'--profile-only'],r/'same_input_profile.log')
        for name,version in arms:
            output=r/name;output.mkdir();(output/'trt_cache').symlink_to(cache,target_is_directory=True)
            task=e/'versions'/version/'participant/pingpang'
            env=os.environ.copy();env.pop('SOLUTION',None);env.pop('Z_AUTO_FINISH_WORKERS',None)
            env['PYTHONPATH']=str(task);env['PYTHONDONTWRITEBYTECODE']='1'
            args=[sys.executable,str(task/'run.py'),'--input',str(data),'--output',str(output),
                  '--solution','participant.z_gap_v001.solution:Solution','--decoder','gpu']
            dump(output/'command.json',dict(args=args,cwd=str(task),version=version,
                module='participant.z_gap_v001.solution:Solution',source_manifest_sha256=sha(e/'versions'/version/'source_manifest.json')))
            call(args,output/'console.log',task,env)
            status=read(output/'run_status.json')
            assert status['status']=='ok' and status['totals']['frames']==2109
            assert status['totals']['ok']==15 and status['validation']['n_errors']==0
            assert status['timing']['engine_build_sec']==0,'Warm-cache timing expected'
            from frozen_scorer import evaluate
            score=evaluate(data/'manifest.json',data/'gt_public.jsonl',output/'predictions.jsonl',output/'run_status.json')
            dump(output/'score.json',score)
            state['completed']+=1;dump(r/'batch_status.json',state)
        after={p.relative_to(cache).as_posix():sha(p) for p in cache.rglob('*.engine')}
        dump(r/'engine_hashes_after.json',after);assert before==after,'TRT cache changed'
        result=dict(scope='Public-development data; speed/output regression only, not generalization',
                    predictions_exact=True,runs={},speed={})
        golden=(r/'Base_A/predictions.jsonl').read_bytes()
        for name,version in arms:
            exact=(r/name/'predictions.jsonl').read_bytes()==golden
            result['predictions_exact'] &= exact
            s=read(r/name/'run_status.json');result['runs'][name]=dict(version=version,timing=s['timing'],
                performance=s['performance'],scores=read(r/name/'score.json')['scores'],predictions_exact=exact)
            for p in sorted((r/name/'diagnostics').glob('*_events.json')):
                x=read(r/'Base_A/diagnostics'/p.name);y=read(p)
                # Preserve raw detections, references' decisions, registration
                # gates, z-event decisions and every new fusion/filter output.
                assert x['raw_detections']==y['raw_detections'],(name,p.name,'ball')
                a0,b0=x['automatic_z'],y['automatic_z']
                def decisions(z):return [(q['frame_id'],q['visibility'],q['geometry']['usable'],q['geometry']['reason']) for q in z['reference_review']]
                assert decisions(a0)==decisions(b0) and a0['reference_frame']==b0['reference_frame'],(name,p.name,'reference')
                def gates(z):return [{k:q.get(k) for k in ['frame_id','status','reason','gates','registration_method']} for q in z['registration']]
                assert gates(a0)==gates(b0),(name,p.name,'registration')
                def project(rows,keys):return [{k:q.get(k) for k in keys} for q in rows]
                assert project(a0['windows'],['center','frames','status','center_is_valley'])==project(b0['windows'],['center','frames','status','center_is_valley']),(name,p.name,'windows')
                assert project(a0['candidates'],['frame_id','height_pass','xy_pass'])==project(b0['candidates'],['frame_id','height_pass','xy_pass']),(name,p.name,'z candidates')
                for k in ['current_2d','events','fused']:assert a0[k]==b0[k],(name,p.name,k)
                def policy_decisions(value):
                    if isinstance(value,dict):return {k:policy_decisions(v) for k,v in value.items()
                        if not isinstance(v,(int,float)) or isinstance(v,bool) or k=='frame_id'}
                    if isinstance(value,list):return [policy_decisions(v) for v in value]
                    return value
                for k in ['z_joint_v001','z_plane_v001','z_gap_v001']:
                    assert policy_decisions(x[k])==policy_decisions(y[k]),(name,p.name,k)
                assert x['z_gap_v001']['final_output']==y['z_gap_v001']['final_output'],(name,p.name,'final output')
                if b0['reference_frame'] is not None:assert b0['streaming']['worker_threads_joined']
        for version in ['baseline','v001','v002']:
            seconds=[s['timing']['infer_sec'] for s in result['runs'].values() if s['version']==version]
            result['speed'][version]=dict(infer_seconds=seconds,median_infer_seconds=statistics.median(seconds),
                median_fps=2109/statistics.median(seconds))
        result['conclusion']='Compare measured speed after all prediction and decision gates pass'
        for version in ['baseline','v001','v002']:
            v=e/'versions'/version
            for rel,h in read(v/'source_manifest.json')['sources'].items():assert sha(v/rel)==h,rel
        dump(r/'comparison.json',result);assert result['predictions_exact'],'Final outputs differ; diagnose before adoption'
        state.update(status='ok',exit_code=0,finished_at=now())
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        state['active_pid']=None;dump(r/'batch_status.json',state)
        (r/'exit_code.txt').write_text(str(state['exit_code'])+'\n',encoding='utf-8')

def profile(e,w,r):
    import cv2,numpy as np,torch
    cv2.setNumThreads(1);torch.set_num_threads(4)
    package=types.ModuleType('gap_speed_profile');package.__path__=[str(e/'versions/v002/participant/pingpang/participant/z_auto_v001')]
    sys.modules[package.__name__]=package
    m=importlib.import_module(package.__name__+'.models');ref=importlib.import_module(package.__name__+'.reference_decode')
    prep=importlib.import_module(package.__name__+'.preprocess')
    table=m.TableModel('cuda:1' if torch.cuda.device_count()>1 else 'cuda:0')
    manifest=read(w/'participant/pingpang/public_data/manifest.json')['videos'];requests=read(e/'analysis/profile_requests.json');rows=[]
    for item in manifest:
        vid=item['video_id'];wanted=set(requests[vid]);cap=cv2.VideoCapture(str(w/'participant/pingpang/public_data'/item['path']));f=0
        try:
            while True:
                ok,bgr=cap.read()
                if not ok:break
                if f in wanted:
                    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,width=rgb.shape[:2]
                    x=(cv2.resize(rgb,table.resolution)/255.-[.485,.456,.406])/[.229,.224,.225]
                    gold=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None]
                    new,_=prep.prepare_table_tensor(rgb,table.resolution)
                    assert torch.equal(gold,new),(vid,f,'network input')
                    heat=table._heat(rgb);full=table.decode(heat,width,h)[0]
                    actual=ref.decode_reference(heat,table.decode,width,h)
                    visible=heat.flatten(2).amax(2)[0].numpy()>=.1
                    assert actual['geometry']==ref.quality(full[:,:2],visible,width,h)
                    ids=actual['decode']['decoded_point_ids']
                    assert np.array_equal(np.asarray([actual['keypoints_xy'][i] for i in ids]),full[ids,:2])
                    rows.append(dict(video_id=vid,frame_id=f,input_tensor_exact=True,QC_and_used_coordinates_exact=True,
                        avoided_fits=len(actual['decode']['skipped_point_ids'])))
                f+=1
        finally:cap.release()
        assert f==item['n_frames']
    assert len(rows)==47
    dump(r/'same_input_and_heat.json',dict(status='ok',samples=rows,model_forwards=47))
    del table
    import gc
    gc.collect();torch.cuda.empty_cache()

if __name__=='__main__':main()
