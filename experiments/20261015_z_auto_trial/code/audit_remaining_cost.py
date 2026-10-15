"""Local audit of frozen v005 timing and three real CPU table outputs; no GT.

CPU stage times cannot estimate GPU network time or competition FPS.
No candidate runtime is modified. Raw model outputs stay in the ignored run.
"""
import argparse, ast, hashlib, importlib, json, sys, time, types
from pathlib import Path
from datetime import datetime, timezone, timedelta

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, x): p.write_bytes((json.dumps(x, ensure_ascii=False, indent=2)+'\n').encode())
def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()

def main():
    a=argparse.ArgumentParser();a.add_argument('--workspace',type=Path,required=True);a.add_argument('--local-dependencies',type=Path,required=True);a.add_argument('--run-id',required=True);a=a.parse_args()
    e=a.workspace/'experiments/20261015_z_auto_trial';v=e/'versions/v005';r=e/'runs'/a.run_id;r.mkdir(parents=True,exist_ok=False)
    state={'status':'running','started_at':now()};dump(r/'run_status.json',state)
    try:
        sources=read(v/'source_manifest.json')['sources']
        for p,h in sources.items(): assert sha(v/p)==h,p
        identity=read(e/'runs/streaming_full_v001/received_identity.json')['files']
        for p,h in identity.items(): assert sha(e/p)==h,p
        result=dict(scope='Local CPU audit, not GPU FPS or estimated GPU gain',event_GT_read=False,server_access=False,source_count=len(sources),original_result_count=len(identity),source_manifest_sha256=sha(v/'source_manifest.json'),timings={},cpu_samples=[])
        for arm in ['New_A','New_B']:
            rows=[]
            for p in sorted((e/'runs/streaming_full_v001'/arm/'diagnostics').glob('*_performance.json')):
                d=read(p);s=d['streaming'];vid=p.name.split('_performance')[0]
                z=read(p.with_name(vid+'_events.json'))['automatic_z'];review=z['reference_review']
                rows.append(dict(video_id=vid,reference_attempts=len(review),invisible_points=sum(sum(not t for t in x['visibility']) for x in review),table_sec=d['table_reference_sec'],finish_wait_sec=s.get('finish_wait_sec',0),worker_sum_sec=s.get('worker_sum_sec',0),reference_features_sec=s.get('reference_features_sec',0),completed_frames=s.get('completed_frames',0),reference_available=s.get('reference_available_at_input_frame'),after_last_worker_to_metrics_sec=(s['registration_lifetime_sec']-s['last_complete_after_reference_sec']) if s.get('last_complete_after_reference_sec') is not None else 0,threads_created=s.get('threads_created',0)))
            result['timings'][arm]=dict(videos=rows,totals={k:sum(x[k] for x in rows) for k in ['reference_attempts','invisible_points','table_sec','finish_wait_sec','worker_sum_sec','reference_features_sec','after_last_worker_to_metrics_sec']})
        sys.path.insert(0,str(a.local_dependencies));pkg=types.ModuleType('audit_v005');pkg.__path__=[str(v/'participant/pingpang/participant/z_auto_v001')];sys.modules['audit_v005']=pkg
        models=importlib.import_module('audit_v005.models')
        import cv2,numpy as np,torch,scipy
        cv2.setNumThreads(1);torch.set_num_threads(4);torch.manual_seed(20261015)
        model=models.TableModel('cpu');result.update(torch=torch.__version__,opencv=cv2.__version__,scipy=scipy.__version__,resolution=list(model.resolution),real_table_forwards=0,training_runs=0)
        paths={x['video_id']:x for x in read(a.workspace/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')}
        manifest={x['video_id']:x for x in read(a.workspace/'participant/pingpang/public_data/manifest.json')['videos']}
        # Preselected prior audit cases: late, middle and three-quarter reference availability.
        for vid in ['v000001','v000019','v000028']:
            path=Path(paths[vid]['path']);assert sha(path)==paths[vid]['expected_sha256'];frame=manifest[vid]['n_frames']//2
            cap=cv2.VideoCapture(str(path))
            for _ in range(frame+1): ok,bgr=cap.read()
            cap.release();assert ok;rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);h,w=rgb.shape[:2]
            t=time.perf_counter();x=(cv2.resize(rgb,model.resolution)/255.-[.485,.456,.406])/[.229,.224,.225];x=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None];prep=time.perf_counter()-t
            t=time.perf_counter()
            with torch.inference_mode(): heat=model.model(x).cpu()
            network=time.perf_counter()-t;result['real_table_forwards']+=1;assert torch.isfinite(heat).all();np.save(r/(vid+'_heat.npy'),heat.numpy())
            repeats=[];expected=None
            for repeat in range(3):
                calls=[];original=model.decode.__globals__['minimize']
                def timed(*args,**kw):
                    begin=time.perf_counter();out=original(*args,**kw);calls.append(dict(sec=time.perf_counter()-begin,nfev=int(out.nfev),nit=int(out.nit),success=bool(out.success)));return out
                model.decode.__globals__['minimize']=timed
                try:
                    t=time.perf_counter();xy=model.decode(heat,w,h);elapsed=time.perf_counter()-t
                finally:model.decode.__globals__['minimize']=original
                if expected is None:expected=xy.copy()
                else:assert np.array_equal(expected,xy)
                repeats.append(dict(decode_sec=elapsed,optimizer_sec=sum(c['sec'] for c in calls),calls=calls))
            result['cpu_samples'].append(dict(video_id=vid,frame=frame,input_sha256=sha(path),heat_shape=list(heat.shape),heat_bytes=heat.numel()*heat.element_size(),heat_sha256=sha(r/(vid+'_heat.npy')),preprocess_sec=prep,cpu_network_sec=network,decode_repeats=repeats,output_xy=expected.tolist(),invisible_points=int((heat.flatten(2).amax(2)<.1).sum())))
            print(json.dumps(dict(video_id=vid,network_sec=network,decode_sec=[x['decode_sec'] for x in repeats],optimizer_sec=[x['optimizer_sec'] for x in repeats])),flush=True)
        # Recheck frozen runtime after instrumentation (only in-memory decoder scope changed).
        for p,h in sources.items():assert sha(v/p)==h,p
        result['status']='ok';dump(r/'result.json',result);dump(e/'analysis'/f'{a.run_id}.json',result)
        state.update(status='ok',finished_at=now(),real_table_forwards=result['real_table_forwards']);dump(r/'run_status.json',state)
    except BaseException as ex:
        state.update(status='failed',finished_at=now(),error=repr(ex));dump(r/'run_status.json',state);raise

if __name__=='__main__':main()
