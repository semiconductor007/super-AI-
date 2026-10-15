"""Real-image streaming equivalence and interrupted-lifecycle checks.

v006 versus frozen v005. Saved ball/table providers isolate scheduling.
Reference providers disclose the skipped coordinates in the new schema. Lifecycle uses the real frozen
CPU z model on identical local registration inputs for both versions. No GT.
This is not a full inference/FPS measurement.
"""
import argparse
import hashlib
import importlib
import json
import subprocess
import sys
import threading
import time
import types
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, x): p.write_bytes((json.dumps(x, ensure_ascii=False, indent=2)+'\n').encode())
def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--run-id', required=True)
    ap.add_argument('--phase', choices=['motion', 'lifecycle', 'interruptions'], required=True)
    ap.add_argument('--local-dependencies', type=Path)
    a = ap.parse_args()
    e = a.workspace/'experiments/20261015_z_auto_trial'
    version = e/'versions/v006'
    task = version/'participant/pingpang'
    sys.path.insert(0, str(task))
    if a.local_dependencies: sys.path.insert(0,str(a.local_dependencies))
    run = e/'runs'/a.run_id
    run.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', started_at=now(), phase=a.phase, rows=[])
    dump(run/'run_status.json', state)
    result = dict(phase=a.phase, model_forwards=0, event_GT_read=False, protected_154_read=False,
                  full_inference_FPS=None, server_access=False, videos=[])
    try:
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        sm = importlib.import_module('participant.z_auto_v001.streaming')
        eng = importlib.import_module('participant.z_auto_v001.engine')
        from core.types import VideoMeta
        identities = {x['video_id']: x for x in read(a.workspace/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')}
        manifest = read(a.workspace/'participant/pingpang/public_data/manifest.json')['videos']
        config = read(task/'participant/z_auto_v001/motion_config.json')
        result.update(opencv=cv2.__version__, workers=8,
                      runtime_sources={str(p.relative_to(version)):sha(p) for p in (task/'participant/z_auto_v001').glob('*.py')})

        def data(entry):
            vid = entry['video_id']
            identity = identities[vid]
            assert sha(Path(identity['path'])) == identity['expected_sha256']
            return read(e/'runs/full_v002/Fusion/diagnostics'/f'{vid}_events.json'), identity

        def frames(path):
            cap = cv2.VideoCapture(str(path))
            try:
                f = 0
                while True:
                    ok, bgr = cap.read()
                    if not ok: break
                    yield f, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    f += 1
            finally: cap.release()

        def table_for(z):
            class SavedTable:
                def __init__(self): self.i=0; self.call_frames=[];self.expected=None
                def infer(self, rgb):
                    r = z['reference_review'][self.i]
                    if self.expected is not None:
                        assert hashlib.sha256(rgb.tobytes()).hexdigest()==self.expected[r['frame_id']], 'Wrong or premature reference image'
                    self.i += 1
                    self.call_frames.append(r['frame_id'])
                    return np.asarray(r['keypoints_xy']), np.asarray(r['visibility'],bool), np.asarray(r['raw_peak'])
                def infer_reference(self,rgb):
                    xy,visible,peak=self.infer(rgb)
                    qc=eng.quality(xy,visible,1920,1080)
                    ids=[0,1,4,5] if qc['reason'] in ['four_confident_in_image_corners_unavailable','degenerate_or_crossed_corners'] else list(range(13))
                    return dict(keypoints_xy=[xy[i].tolist() if i in ids else None for i in range(13)],visibility=visible.astype(int).tolist(),raw_peak=peak.tolist(),geometry=qc,decode=dict(decoded_point_ids=ids,skipped_point_ids=[i for i in range(13) if i not in ids],skipped_coordinates='not_computed',original_gaussian_fit=True))
            return SavedTable()

        if a.phase == 'motion':
            local = threading.local()
            traces, active_trace = {}, None
            original_one, original_fit = sm.RegistrationKernel.one, sm.fit_frame
            def digest_array(x):
                if x is None: return None
                return hashlib.sha256(np.asarray(x).tobytes()).hexdigest()
            def traced_one(kernel, f, image):
                local.frame = f
                return original_one(kernel, f, image)
            def traced_fit(kp, des, rkp, rdes, centroid, cfg, matcher):
                record = None
                if local.frame in selected:
                    record = dict(des=digest_array(des), reference_des=digest_array(rdes),
                        keypoints=digest_array([[*k.pt,k.size,k.angle,k.response,k.octave,k.class_id] for k in kp]),
                        reference_keypoints=digest_array([[*k.pt,k.size,k.angle,k.response,k.octave,k.class_id] for k in rkp]))
                class Proxy:
                    def knnMatch(self, *args, **kwargs):
                        values = matcher.knnMatch(*args, **kwargs)
                        if record is not None:
                            record['forward'] = digest_array([[m.queryIdx,m.trainIdx,m.distance] for row in values for m in row])
                        return values
                    def match(self, *args, **kwargs):
                        values = matcher.match(*args, **kwargs)
                        if record is not None: record['reverse'] = digest_array([[m.queryIdx,m.trainIdx,m.distance] for m in values])
                        return values
                value = original_fit(kp,des,rkp,rdes,centroid,cfg,Proxy())
                if record is not None: traces[active_trace][local.frame] = record
                return value
            with patch.object(sm.RegistrationKernel, 'one', traced_one), patch.object(sm, 'fit_frame', traced_fit):
                for entry in manifest:
                    d, identity = data(entry); z=d['automatic_z']; ref=z['reference_frame']
                    if ref is None: continue
                    vid=entry['video_id']; gray=[]
                    for f,rgb in frames(identity['path']): gray.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(960,540)))
                    assert len(gray)==entry['n_frames']
                    xy=next(r['keypoints_xy'] for r in z['reference_review'] if r['frame_id']==ref)
                    saved=read(e/'runs/accel_motion_v001'/f'{vid}_registration.json')['new']
                    ids=[r['frame_id'] for r in saved if r['frame_id']!=ref]
                    selected=set([ids[0],ids[len(ids)//2],ids[-1]])
                    kernel=sm.RegistrationKernel(gray[ref],ref,xy,config)
                    traces={'serial':{},'stream':{}}; active_trace='serial'
                    for f in selected:
                        assert kernel.one(f,gray[f]) == next(r for r in saved if r['frame_id']==f)
                    active_trace='stream'
                    stream=sm.RegistrationStream(gray,ref,xy,config,8)
                    try:
                        # Availability only increases. Tasks see the original immutable arrays.
                        for i in range(0,len(ids),7): stream.offer(ids[i:i+7])
                        actual, metrics=stream.finish(16)
                    finally: stream.close()
                    assert actual==saved, vid+' changed registration'
                    assert traces['serial']==traces['stream'], vid+' changed descriptors/matches'
                    assert metrics['maximum_pending']<=32 and metrics['maximum_live_threads']<=16
                    assert metrics['streaming_maximum_pending']<=16 and metrics['streaming_maximum_live_threads']<=8
                    assert not [t for t in threading.enumerate() if t.name=='z_registration']
                    row=dict(video_id=vid, input_sha256=identity['expected_sha256'], frames=len(actual),
                        all_registration_exact=True, descriptor_and_matching_trace_frames=sorted(selected),
                        descriptor_and_matching_traces_exact=True, metrics=metrics)
                    dump(run/f'{vid}.json',dict(row=row,trace=traces['stream']))
                    result['videos'].append(row); state['rows'].append(row);dump(run/'run_status.json',state)
                    print(json.dumps(row),flush=True)
            result['total_registered_frames']=sum(r['frames'] for r in result['videos'])
        else:
            from participant.z_auto_v001.solution import Solution
            from participant.e05_gap_v001.solution import RecordingDetector
            sol=Solution();sol.finish_workers=16
            real_z=None; old_engine=None
            if a.phase=='lifecycle':
                import torch
                torch.set_num_threads(4)
                from participant.z_auto_v001.models import ZModel
                real_z=ZModel('cpu',16)
                old_path=e/'versions/v005/participant/pingpang/participant/z_auto_v001'
                package=types.ModuleType('old_streaming_control');package.__path__=[str(old_path)]
                sys.modules['old_streaming_control']=package
                old_engine=importlib.import_module('old_streaming_control.engine')
                import ast
                def z_source(p):
                    node=next(n for n in ast.parse(p.read_text(encoding='utf-8')).body if isinstance(n,ast.ClassDef) and n.name=='ZModel')
                    return ast.dump(node)
                assert z_source(old_path/'models.py')==z_source(task/'participant/z_auto_v001/models.py')
                result['z_windows_per_arm']=0
                result['local_extra_dependencies']=str(a.local_dependencies) if a.local_dependencies else None

            class RealZRecorder:
                def __init__(self): self.calls=[];self.forward_batches=0
                def predict(self,windows,*args):
                    self.calls.append([dict(xy=np.asarray(w['xy']).tolist(),times=np.asarray(w['times']).tolist(),frames=w['frames']) for w in windows])
                    self.forward_batches+=(len(windows)+15)//16
                    return real_z.predict(windows,*args)

            def prepare(entry, use_replay_motion=False):
                d,identity=data(entry);z=d['automatic_z'];frozen=read(e/'runs/accel_numeric_v002'/f"{entry['video_id']}_z.json")
                table=table_for(z)
                table.expected={}
                class Detector:
                    def reset(self): self.i=0
                    def detect(self,*args):
                        row=d['raw_detections'][self.i];self.i+=1;return row['detection']
                class Prior:
                    def locate(self,*args): return None,dict(observations=d['e06']['prior']['observations'])
                class ReplayZ:
                    def predict(self, windows, *args):
                        expected=frozen['windows'][0] if frozen['windows'] else []
                        assert [dict(xy=np.asarray(w['xy']).tolist(), times=np.asarray(w['times']).tolist(),frames=w['frames']) for w in windows]==expected
                        return [np.asarray(x,dtype=np.float32) for x in frozen['positions']]
                sol.engine=eng.Engine(table,RealZRecorder() if real_z is not None else ReplayZ(),8)
                sol.det=RecordingDetector(Detector());sol.locator=Prior();sol.input_root=a.workspace
                sol.output=run/'diagnostics';sol.output.mkdir(exist_ok=True)
                meta=VideoMeta.from_entry(dict(entry,path=identity['path']))
                sol.reset(meta)
                return d,z,frozen,table,meta,identity

            def feed(meta,identity,limit=None):
                for f,rgb in frames(identity['path']):
                    if limit is not None and f>=limit: break
                    if f in sol.reference_frames:sol.engine.table.expected[f]=hashlib.sha256(rgb.tobytes()).hexdigest()
                    assert sol.process_frame(rgb,dict(frame_id=f,width=meta.width,height=meta.height,video_id=meta.video_id,pts=None))==[]

            if a.phase=='lifecycle':
                for entry in manifest:
                    d,z,frozen,table,meta,identity=prepare(entry)
                    try:
                        feed(meta,identity)
                        local_gray,local_references=sol.gray,sol.references
                        output=[p.to_dict() for p in sol.finish_video(meta)]
                        actual=sol.event_diagnostics['automatic_z']
                        assert actual['current_2d']==z['current_2d'] and sol.det.rows==d['raw_detections']
                        assert len(actual['reference_review'])==len(z['reference_review'])
                        for ar,br in zip(actual['reference_review'],z['reference_review']):
                            for field in ['frame_id','visibility','raw_peak','geometry']:assert ar[field]==br[field]
                            for i in ar['decode']['decoded_point_ids']:assert ar['keypoints_xy'][i]==br['keypoints_xy'][i]
                            for i in ar['decode']['skipped_point_ids']:assert ar['keypoints_xy'][i] is None
                        if actual['reference_frame'] is not None:
                            chosen=next(r for r in actual['reference_review'] if r['frame_id']==actual['reference_frame'])
                            assert chosen['decode']['decoded_point_ids']==list(range(13))
                        old_z=RealZRecorder()
                        control=old_engine.Engine(table_for(z),old_z,8)
                        saved=[]
                        if z['reference_frame'] is not None:
                            saved=read(e/'runs/accel_motion_v001'/f'{meta.video_id}_registration.json')['new']
                            assert actual['registration']==saved
                        control.motion=lambda *args,**kwargs:saved
                        events,control_diag=control.evaluate(local_gray,local_references,sol.det.rows,meta,np.arange(meta.n_frames)/sol.actual_fps)
                        assert sol.engine.z.calls==old_z.calls, meta.video_id+' changed actual CPU z inputs'
                        assert actual['windows']==control_diag['windows'] and actual['candidates']==control_diag['candidates']
                        assert actual['events']==events
                        expected,_=old_engine.fuse(events,z['current_2d'])
                        assert output==expected
                        result['z_windows_per_arm']+=control_diag.get('inferred_windows',0)
                        result['model_forwards']+=old_z.forward_batches+sol.engine.z.forward_batches
                        assert table.call_frames==[r['frame_id'] for r in z['reference_review']]
                        assert sol.finish_video(meta)==[]
                        assert not [t for t in threading.enumerate() if t.name=='z_registration']
                        row=dict(video_id=meta.video_id, frames=meta.n_frames, predictions_exact=True,
                            raw_detections_exact=True, reference_attempts_exact=True, registration_and_windows_exact=True,
                            real_cpu_z_outputs_exact=True, saved_GPU_predictions_equal=output==frozen['fused'],
                            reference_calls=len(table.call_frames), repeat_finish_empty=True, streaming=actual['streaming'])
                        result['videos'].append(row);state['rows'].append(row);dump(run/'run_status.json',state)
                        print(json.dumps(row),flush=True)
                    finally: sol.pipeline.close()
            else:
                entry=next(v for v in manifest if v['video_id']=='v000019')
                checks=[]
                # A real supported-reference video, interrupted after workers start.
                d,z,frozen,table,meta,identity=prepare(entry)
                feed(meta,identity,limit=meta.n_frames//2+4)
                assert sol.pipeline.registration is not None
                sol.reset(meta)
                assert not [t for t in threading.enumerate() if t.name=='z_registration']
                checks.append('mid_video_reset_joins_workers')
                # The real table model is stateless; reset this test-only
                # sequential response cursor for the same video's second pass.
                table.i=0;table.expected={};table.call_frames=[]
                feed(meta,identity,limit=meta.n_frames//2+4)
                try:
                    sol.process_frame(np.zeros((2,2,3),np.uint8),dict(frame_id=sol.processed,width=1920,height=1080))
                    raise AssertionError('Expected dimensions failure')
                except ValueError as ex: assert 'dimensions' in str(ex)
                assert not [t for t in threading.enumerate() if t.name=='z_registration']
                checks.append('process_exception_joins_workers')

                d,z,frozen,table,meta,identity=prepare(entry)
                saved_one=sm.RegistrationKernel.one
                def failing_one(kernel,f,image):
                    if f!=kernel.reference: raise RuntimeError('injected worker failure')
                    return saved_one(kernel,f,image)
                with patch.object(sm.RegistrationKernel,'one',failing_one):
                    try: feed(meta,identity,limit=meta.n_frames//2+4)
                    except RuntimeError as ex: assert 'injected worker failure' in str(ex)
                    else:
                        try: sol.pipeline.registration.finish()
                        except RuntimeError as ex: assert 'injected worker failure' in str(ex)
                        else: raise AssertionError('Worker failure was swallowed')
                sol.pipeline.close()
                assert not [t for t in threading.enumerate() if t.name=='z_registration']
                checks.append('worker_exception_propagated_and_joined')

                # Exercise the unchanged official _infer failure path, which does
                # not call Solution.finish_video on decoder failure.
                import core.runner as runner_module
                class Writer:
                    def write(self,*args): raise AssertionError('Unexpected early predictions')
                d,z,frozen,table,meta,identity=prepare(entry)
                def broken_decoder(*args):
                    for f,rgb in frames(identity['path']):
                        if f>=meta.n_frames//2+4: raise runner_module.DecoderError('injected final-video decoder failure')
                        if f in sol.reference_frames:sol.engine.table.expected[f]=hashlib.sha256(rgb.tobytes()).hexdigest()
                        yield f,rgb
                runner=runner_module.Runner(sol,a.workspace,run,logger=None,decoder='cpu')
                with patch.object(runner_module,'decode_video',broken_decoder):
                    try: runner._infer(meta,Writer(),'cpu')
                    except runner_module.DecoderError: pass
                    else: raise AssertionError('Expected decoder failure')
                deadline=time.monotonic()+15
                while any(t.name=='z_registration' for t in threading.enumerate()) and time.monotonic()<deadline:
                    time.sleep(.05)
                assert not [t for t in threading.enumerate() if t.name=='z_registration']
                sol.pipeline.close()
                checks.append('official_decoder_failure_idle_workers_expire_without_finish')

                # An interpreter exiting without finish must wait for finite
                # non-daemon work and exit, rather than hang on a persistent pool.
                script='''
import sys,time,numpy as np
sys.path.insert(0,sys.argv[1])
from participant.z_auto_v001 import streaming as s
class Kernel:
 def __init__(self,*args): pass
 def one(self,f,img):
  time.sleep(.02)
  return dict(frame_id=f)
s.RegistrationKernel=Kernel
x=s.RegistrationStream([np.zeros((2,2),np.uint8) for _ in range(20)],0,[],{},8)
x.offer(range(1,20))
print('simulated decoder failure; omit finish and close',flush=True)
'''
                proc=subprocess.run([sys.executable,'-c',script,str(task)],capture_output=True,text=True,timeout=30)
                assert proc.returncode==0,proc.stderr
                checks.append('interpreter_exit_no_persistent_worker_hang')
                # Cancel while a bounded queue contains work; no queued job can
                # strand close, and running jobs must finish before return.
                class SlowKernel:
                    def __init__(self,*args):self.reference=0
                    def one(self,f,img):
                        if f:time.sleep(.04)
                        return dict(frame_id=f)
                with patch.object(sm,'RegistrationKernel',SlowKernel):
                    x=sm.RegistrationStream([np.zeros((2,2),np.uint8) for _ in range(80)],0,[],{},8)
                    x.offer(range(1,80));assert len(x.pending)==16;x.close();x.close()
                    assert not [t for t in threading.enumerate() if t.name=='z_registration']
                    assert not x.pending and x.tasks.unfinished_tasks==0
                checks.append('full_pending_queue_cancel_and_repeated_close_no_hang')
                result['checks']=checks
                print(json.dumps(dict(checks=checks)),flush=True)

        state.update(status='ok',finished_at=now(),exit_code=0)
        result.update(status='ok',started_at=state['started_at'],finished_at=state['finished_at'])
        dump(run/'result.json',result);dump(e/'analysis'/f'{a.run_id}.json',result)
    except BaseException as ex:
        state.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(ex).__name__}: {ex}')
        raise
    finally:
        dump(run/'run_status.json',state)
        (run/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())


if __name__=='__main__': main()
