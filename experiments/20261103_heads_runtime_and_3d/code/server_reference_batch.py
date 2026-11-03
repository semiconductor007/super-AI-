"""Two fixed native10 reference arms; model execution only with --execute."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
import threading
import time
import traceback
from reference_bundle import SMOKE_IDS, PROTOCOL_SHA, verify_bundle, load, save, sha, require
from reference_parent_io import inputs, decoded_frames, check_command, observe_resources

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bundle-root',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args(); base=a.bundle_root.resolve(); out=a.output.resolve()
    require(not out.exists(),'Preserve prior run');out.mkdir(parents=True)
    started=time.perf_counter(); models=None; thread=None; samples=[]; stop=threading.Event()
    status=dict(schema='reference_runtime_comparison_batch.v1',completed=False,exit_code=1,pid=os.getpid(),argv=sys.argv,
        started_utc=datetime.now(timezone.utc).isoformat(),execute_requested=a.execute,arms=[],model_load_attempts=0,
        training_runs=0,scoring_runs=0,event_outputs=False,automatic_retries=0,automatic_expansion=False)
    (out/'batch.pid').write_text(str(os.getpid())+'\n')
    def termination(signum,frame):raise KeyboardInterrupt('Fixed batch terminated')
    try:
        _,plan=verify_bundle(base); videos,observations,candidates=inputs(base,plan)
        status.update(protocol_sha256=PROTOCOL_SHA,payload_manifest_sha256=sha(base/'PAYLOAD_MANIFEST.json'),
            plan_sha256=sha(base/'data/evidence_plan_v001.json'),input_identity_verified=True)
        commands=[['nvidia-smi','-L'],['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader']]
        for task in ('pingpang','basketball'):
            commands.extend([[sys.executable,'-B',f'/mnt/storage/participant/{task}/integrity.py','--verify'],
                             [sys.executable,'-B',f'/mnt/storage/participant/{task}/scripts/check_env.py']])
        save(out/'plan.json',dict(arm_order=['strict','repair'],videos=SMOKE_IDS,candidates_per_arm=143,
            frames_per_arm=3080,total_decoded_frames=6160,model_loads=1,table_calls_max=100,lifting_windows_max=286,
            commands=commands,execute=a.execute,timeout_seconds=1200,default_entry_changed=False))
        if not a.execute:
            status.update(exit_code=0,plan_validated=True,models_loaded=0)
            print('Plan-only valid: strict+repair, same10/143 each, no model import.');return 0
        require(sys.platform=='linux','Real execution requires frozen Linux GPU environment')
        signal.signal(signal.SIGTERM,termination);signal.signal(signal.SIGALRM,termination);signal.alarm(1200)
        for k in list(os.environ):
            if k in ('PYTHONPATH','SOLUTION','DECODER') or k.startswith('PINGPANG_'):os.environ.pop(k,None)
        os.environ.update(CUDA_VISIBLE_DEVICES='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONDONTWRITEBYTECODE='1')
        checks=out/'checks';checks.mkdir()
        for i,cmd in enumerate(commands):
            text=check_command(cmd,checks,f'preflight_{i:02d}')
            if i==1:require(not text.strip(),'Existing GPU work; stop')
        import av,torch,numpy as np,cv2
        require(torch.__version__.split('+')[0]=='2.1.2' and np.__version__=='1.26.4' and av.__version__=='17.1.0','Fixed environment differs')
        cv2.setNumThreads(1);torch.set_num_threads(2)
        save(out/'environment.json',dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,pyav=av.__version__,opencv=cv2.__version__))
        sys.path.insert(0,str(base/'version/participant/pingpang'))
        from participant.reference_native_evidence_v001.models import PublicModels
        from participant.reference_native_evidence_v001.evidence import extract_video
        thread=threading.Thread(target=observe_resources,args=(out/'resource_samples.jsonl',stop,samples),daemon=True);thread.start()
        w=base/'version/participant/pingpang/participant/weights/public'
        status['model_load_attempts']=1;save(out/'batch_status.json',status)
        models=PublicModels(table_weights=w/'table_keypoints_b2.pt',lifting_weights=w/'uplifting_ours.pt',device='cuda:0',batch_size=16)
        save(out/'models_loaded.json',models.receipt())
        selected={v['video_id']:v for v in plan['videos'] if v['selected_for_first_smoke']}
        strict_rgb={}
        for arm in ('strict','repair'):
            arm_start=time.perf_counter();before=models.receipt()
            arm_status=dict(arm=arm,status='running',videos=[],model_receipt_before=before)
            status['arms'].append(arm_status)
            for vid in SMOKE_IDS:
                v,p=videos[vid],selected[vid];folder=out/'arms'/arm/'videos'/vid;folder.mkdir(parents=True)
                current=dict(video_id=vid,status='running',candidates=len(candidates[vid]),model_receipt_before=models.receipt())
                arm_status['videos'].append(current);save(out/'batch_status.json',status)
                t=time.perf_counter(); frames=decoded_frames(base/p['bundle_media_path'],v,folder/'rgb_frames.jsonl')
                try:
                    result=extract_video(meta=dict(video_id=vid,width=v['width'],height=v['height'],frame_count=v['frame_count'],media_sha256=v['media_sha256']),
                        native_pts=v['pts_seconds'],observations=[dict(frame_id=o['native_frame'],**o['detection']) for o in observations[vid] if not o['center_is_padding'] and o['detection'] is not None],
                        candidates=[dict(candidate_id=c['candidate_id'],frame_id=c['native_frame'],pts_seconds=c['native_pts_seconds'],**{k:c['center_observation'][k] for k in ('x','y','conf')}) for c in candidates[vid]],
                        frames=frames,models=models,reference_policy=arm)
                    require(len(result['windows'])==len(candidates[vid]) and {r['candidate_id'] for r in result['windows']}=={c['candidate_id'] for c in candidates[vid]},'Candidate coverage differs')
                    require(all(r['status'] in ('inferred','unavailable') for r in result['windows']),'Incomplete candidate disposition')
                    require(len(result['reference']['attempts'])<=5 and 'events' not in result,'Budget/scope violation')
                    rgb=result['image_identity']['rgb_sequence_sha256']
                    if arm=='strict':strict_rgb[vid]=rgb
                    else:require(rgb==strict_rgb[vid],'Arm RGB sequence differs')
                    save(folder/'evidence.json',result)
                    current.update(status='completed',window_statuses=dict(Counter(r['status'] for r in result['windows'])),
                        unavailable_reasons=dict(Counter(r['reason'] for r in result['windows'] if r['status']=='unavailable')),
                        rgb_sequence_sha256=rgb,evidence_sha256=sha(folder/'evidence.json'),rgb_hashes_sha256=sha(folder/'rgb_frames.jsonl'))
                    print(arm,vid,current['window_statuses'],flush=True)
                except BaseException as error:
                    current.update(status='failed',error=f'{type(error).__name__}: {error}');raise
                finally:
                    frames.close();current.update(wall_seconds=time.perf_counter()-t,model_receipt_after=models.receipt())
                    save(folder/'receipt.json',current);save(out/'batch_status.json',status)
            after=models.receipt();delta={k:after['counts'][k]-before['counts'][k] for k in after['counts']}
            require(delta['table_model_attempts']<=50 and delta['lifting_windows_attempted']<=143,'Arm invocation budget exceeded')
            arm_status.update(status='completed',wall_seconds=time.perf_counter()-arm_start,model_receipt_after=after,model_count_delta=delta,
                timing_scope='This arm decode/table/registration/lifting/output; shared preflight/model load excluded')
            save(out/'arms'/arm/'receipt.json',arm_status)
        require(len(status['arms'])==2 and all(len(r['videos'])==10 for r in status['arms']),'Incomplete arms')
        verify_bundle(base);status.update(completed=True,exit_code=0,arm_rgb_equal=True)
    except BaseException as error:
        status.update(error=f'{type(error).__name__}: {error}',traceback=traceback.format_exc());print(status['traceback'],flush=True)
    finally:
        if models is not None:
            try:status['models_final']=models.receipt();models.close();status['models_closed']=True
            except BaseException as error:status.update(completed=False,exit_code=1,close_error=str(error))
        if sys.platform=='linux' and a.execute:signal.alarm(0)
        stop.set()
        if thread:thread.join(timeout=7)
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(),runner_wall_seconds=time.perf_counter()-started,
            resource_samples=len(samples),resource_scope='Observed samples, physical GPU0 device-wide; not exact process peaks')
        status['resource_observed_peaks']={k:max((r[k] for r in samples if k in r),default=None) for k in ('VmRSS_mb','VmHWM_mb','device_memory_used_mb','device_gpu_utilization_percent')}
        save(out/'batch_status.json',status);(out/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')
    return status['exit_code']

if __name__=='__main__':raise SystemExit(main())
