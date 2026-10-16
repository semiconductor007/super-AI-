"""Compare real CPU LK pipelines and exercise explicit cancellation. No GT."""
import argparse
import hashlib
import importlib
import io
import json
import sys
import threading
import time
import types
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path
from unittest.mock import patch

sys.dont_write_bytecode = True
W = Path(__file__).resolve().parents[3]
E = Path(__file__).resolve().parents[1]
P = W/'experiments/20261015_e05_z_gap_intake/received/20261015_e05_z_gap_final'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
def now(): return datetime.now(timezone(timedelta(hours=8))).isoformat()
def load(name, root):
    package = types.ModuleType(name); package.__path__ = [str(root)]
    sys.modules[name] = package
    return importlib.import_module(name+'.streaming')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run-id',required=True)
    ap.add_argument('--phase',choices=['motion','interruptions'],required=True);a=ap.parse_args()
    run=E/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),phase=a.phase);dump(run/'run_status.json',state)
    try:
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        suffix='participant/pingpang/participant/z_auto_v001'
        old=load('gap_speed_old',E/'versions/baseline'/suffix)
        new=load('gap_speed_new',E/'versions/v001'/suffix)
        result=dict(phase=a.phase,opencv=cv2.__version__,GT_read=False,model_forwards=0,
                    full_inference_FPS=None,server_access=False,checks=[])
        cfg=read(E/'versions/v001'/suffix/'motion_config.json')
        if a.phase=='motion':
            with zipfile.ZipFile(P/'evidence/研究与完整证据.zip') as z:
                n=next(n for n in z.namelist() if n.endswith('完整运行全部证据.zip'))
                archive=zipfile.ZipFile(io.BytesIO(z.read(n)))
            identities=read(W/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')
            for identity in identities:
                vid=identity['video_id'];d=json.loads(archive.read(f'runs/Gap_A/diagnostics/{vid}_events.json'))
                refs=d['automatic_z']['reference_review'];path=Path(identity['path'])
                assert sha(path)==identity['expected_sha256']
                cap=cv2.VideoCapture(str(path));gray=[];images={};requested={r['frame_id'] for r in refs}
                try:
                    while True:
                        ok,bgr=cap.read()
                        if not ok:break
                        f=len(gray);rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                        gray.append(cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(960,540)))
                        if f in requested:images[f]=rgb
                finally:cap.release()
                assert len(gray)==d['processed_frames']
                class SavedTable:
                    def __init__(self,early):self.index=0;self.early=early
                    def infer(self,rgb):
                        r=refs[self.index];self.index+=1
                        assert np.array_equal(rgb,images[r['frame_id']])
                        return np.asarray(r['keypoints_xy']),np.asarray(r['visibility'],bool),np.asarray(r['raw_peak'])
                    def infer_reference(self,rgb):
                        xy,visible,peak=self.infer(rgb);q=new.quality(xy,visible,1920,1080)
                        ids=[0,1,4,5] if self.early and q['reason'] in (
                            'four_confident_in_image_corners_unavailable','degenerate_or_crossed_corners') else list(range(13))
                        return dict(keypoints_xy=[xy[i].tolist() if i in ids else None for i in range(13)],
                                    visibility=visible.astype(int).tolist(),raw_peak=peak.tolist(),geometry=q)
                n=len(gray);meta=types.SimpleNamespace(n_frames=n,width=1920,height=1080)
                # Saved evidence contains no video images for other priority frames;
                # selector calls only the recorded ordered reference requests.
                outputs=[]
                for module,early in [(old,False),(new,True)]:
                    pipeline=module.VideoPipeline(SavedTable(early),meta,cfg,16,True)
                    try:prepared=pipeline.finish(gray,images,d['raw_detections'])
                    finally:pipeline.close()
                    assert [r['frame_id'] for r in prepared['review']]==[r['frame_id'] for r in refs]
                    if prepared['chosen'] is not None:
                        assert prepared['stream_metrics']['worker_threads_joined']
                        assert prepared['stream_metrics']['maximum_live_threads']<=16
                        assert prepared['stream_metrics']['maximum_pending']<=32
                    outputs.append(prepared)
                x,y=outputs
                assert x['chosen']==y['chosen'],vid
                assert x['registration']==y['registration'],vid
                result['checks'].append(dict(video_id=vid,input_sha256=sha(path),
                    reference_exact=True,registration_rows=len(x['registration']),
                    registration_exact=True,workers=16))
                dump(run/'progress.json',result)
                print(vid,len(x['registration']),'exact',flush=True)
            result['total_registration_rows']=sum(x['registration_rows'] for x in result['checks'])
            assert result['total_registration_rows']==1279
            archive.close()
        else:
            class Kernel:
                def __init__(self,*args):pass
                def one(self,f,image):
                    time.sleep(.002)
                    if f==31 and fail[0]:raise RuntimeError('injected worker failure')
                    return {'frame_id':f}
            for case in ['normal_finish','cancel_full_queue','worker_failure','idle_expiry','repeat_close']:
                fail=[case=='worker_failure'];gray=[None]*64
                with patch.object(new,'RegistrationKernel',Kernel),patch.object(new,'LKRegistrationKernel',lambda kernel,image:kernel):
                    stream=new.RegistrationStream(gray,0,[],cfg,4)
                    try:
                        stream.offer(range(64))
                        if case=='cancel_full_queue':stream.close()
                        elif case=='idle_expiry':
                            while stream.pending or stream.deferred:
                                stream.pump();time.sleep(.001)
                            time.sleep(.07);assert not any(t.is_alive() for t in stream.threads)
                        else:
                            try:rows,metrics=stream.finish()
                            except RuntimeError:
                                assert fail[0];assert stream.closed
                            else:
                                assert not fail[0];assert [r['frame_id'] for r in rows]==list(range(64))
                                assert metrics['worker_threads_joined']
                    finally:stream.close();stream.close()
                    assert not stream.threads and stream.gray is None
                    assert stream.tasks.unfinished_tasks==0
                assert not [t for t in threading.enumerate() if t.name=='z_registration']
                result['checks'].append(dict(case=case,joined=True,queue_balanced=True))
        result['status']='ok';dump(run/'result.json',result)
        dump(E/'analysis'/f'{a.run_id}.json',result)
        state.update(status='ok',exit_code=0,finished_at=now())
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        dump(run/'run_status.json',state)
        (run/'exit_code.txt').write_text(str(state['exit_code'])+'\n',encoding='utf-8')

if __name__=='__main__':main()
