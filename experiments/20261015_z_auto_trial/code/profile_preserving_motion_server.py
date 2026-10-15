"""Bounded server CPU profile and exact old/new registration prerequisite.

Three predefined reference-availability cases, no GT/model inference. Images
are decoded once by the same CPU path for both registration implementations.
"""
import argparse
import hashlib
import importlib
import json
import sys
import threading
import time
import types
from pathlib import Path


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--finish-workers',type=int,choices=[8,16],default=8);a=ap.parse_args()
    assert not a.output.exists()
    import cv2,numpy as np
    cv2.setNumThreads(1)
    e=a.workspace/'experiments/20261015_z_auto_trial'
    for version,name in [('v005','profile_old'),('v006','profile_new')]:
        module=types.ModuleType(name);module.__path__=[str(e/'versions'/version/'participant/pingpang/participant/z_auto_v001')];sys.modules[name]=module
    old=importlib.import_module('profile_old.engine');new=importlib.import_module('profile_new.streaming')
    manifest={r['video_id']:r for r in read(a.workspace/'participant/pingpang/public_data/manifest.json')['videos']}
    identity=read(e/'server_input_manifest.json')['files'];cfg=read(e/'versions/v006/participant/pingpang/participant/z_auto_v001/motion_config.json')
    result=dict(scope='CPU registration only, not competition FPS; reference cases fixed before profiling',opencv=cv2.__version__,
                old_workers=8,new_workers=8,finish_workers=a.finish_workers,model_forwards=0,event_GT_read=False,videos=[])
    original_cv=new.cv2
    sums={};lock=threading.Lock()
    def record(key,elapsed):
        with lock:sums[key]=sums.get(key,0.)+elapsed
    class TimedSift:
        def __init__(self,inner):self.inner=inner
        def detectAndCompute(self,*args):
            t=time.perf_counter();r=self.inner.detectAndCompute(*args);record('features_worker_sum_sec',time.perf_counter()-t);return r
    class TimedMatcher:
        def __init__(self,inner):self.inner=inner
        def knnMatch(self,*args,**kwargs):
            t=time.perf_counter();r=self.inner.knnMatch(*args,**kwargs);record('forward_match_worker_sum_sec',time.perf_counter()-t);return r
        def match(self,*args,**kwargs):
            t=time.perf_counter();r=self.inner.match(*args,**kwargs);record('reverse_match_worker_sum_sec',time.perf_counter()-t);return r
    class Proxy:
        def __getattr__(self,name):return getattr(original_cv,name)
        def SIFT_create(self,*args,**kwargs):return TimedSift(original_cv.SIFT_create(*args,**kwargs))
        def BFMatcher(self,*args,**kwargs):return original_cv.BFMatcher(*args,**kwargs)
    original_fit=new.fit_frame
    def fit(*args,**kwargs):
        matcher=args[-1]
        return original_fit(*args[:-1],TimedMatcher(matcher),**kwargs)
    # fit_frame resides in its own module, so instrument BF calls at its argument.
    new.cv2=Proxy();new.fit_frame=fit
    try:
        for vid in ['v000001','v000019','v000028']:
            entry=manifest[vid];path=a.workspace/'participant/pingpang/public_data'/entry['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==identity[entry['path']]
            d=read(e/'runs/full_v002/Fusion/diagnostics'/f'{vid}_events.json');z=d['automatic_z'];ref=z['reference_frame']
            xy=next(r['keypoints_xy'] for r in z['reference_review'] if r['frame_id']==ref)
            cap=cv2.VideoCapture(str(path));gray=[]
            while True:
                ok,bgr=cap.read()
                if not ok:break
                rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);gray.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(960,540)))
            cap.release();assert len(gray)==entry['n_frames']
            ids=[r['observed_frame_id'] for r in d['raw_detections'] if not r['center_is_padding'] and r['detection'] is not None and r['detection']['conf']>=.75]
            t=time.perf_counter();gold=old.register_frames(gray,ref,xy,cfg,8,frame_ids=ids);old_sec=time.perf_counter()-t
            sums.clear();t=time.perf_counter();stream=new.RegistrationStream(gray,ref,xy,cfg,8)
            try:stream.offer(ids);actual,metrics=stream.finish(a.finish_workers)
            finally:stream.close()
            new_sec=time.perf_counter()-t
            assert actual==gold,vid+' fixed-input CPU registration changed'
            result['videos'].append(dict(video_id=vid,frames=len(actual),registration_exact=True,
                old8_serial_end_wall_sec=old_sec,new8_optional16_queue_wall_sec=new_sec,streaming=metrics,
                profiling_worker_sums=dict(sums),warning='All frames offered together; not streaming overlap or complete inference speed'))
        result['status']='ok'
    finally:new.cv2=original_cv;new.fit_frame=original_fit
    a.output.write_bytes((json.dumps(result,indent=2)+'\n').encode());print(json.dumps(result,indent=2))


if __name__=='__main__':main()
