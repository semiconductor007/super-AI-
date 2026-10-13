"""State safety checks and actual B0/candidate fallback lifecycle replay."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace,ModuleType
import sys
import numpy as np


def load(p):return json.loads(p.read_text(encoding='utf8'))
def rows(p):return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    task=exp/'versions/v003/participant/pingpang';sys.path.insert(0,str(task))
    stub=ModuleType('participant.ball_detector');stub.BallDetector=lambda *a,**kw:None
    sys.modules['participant.ball_detector']=stub
    from participant.solution import Solution as B0
    from participant.e06_v003.solution import Solution as E06
    from participant.e06_v003.state import region_at,select
    from participant.e06_v003.surface import changed,signature
    from core.types import VideoMeta
    cfg=load(task/'participant/e06_v003/config.json');checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    meta=SimpleNamespace(n_frames=50,fps=25,width=1920,height=1080)
    samples=[dict(frame_id=f,state='usable',reason='synthetic_support',region=[[100,100],[500,100],[500,400],[100,400]],
                  coverage_evidence={'synthetic':True},uncertainty_px=9.) for f in (0,12,24,36,49)]
    check('three bracketed consistent samples',region_at(18,samples,[],meta,cfg)['state']=='usable')
    check('no cross-cut use',region_at(18,samples,[16],meta,cfg)['state']!='usable')
    damaged=deepcopy(samples);damaged[1]['state']='uncertain'
    check('uncertain sample disables prior',region_at(18,damaged,[],meta,cfg)['state']=='uncertain')
    check('missing samples fallback',region_at(18,samples[:1],[],meta,cfg)['state']!='usable')
    distant=deepcopy(samples);distant[1]['region']=[[1000,100],[1400,100],[1400,400],[1000,400]]
    check('inconsistent region disables prior',region_at(18,distant,[],meta,cfg)['state']=='uncertain')
    check('no unbracketed extrapolation',region_at(0,samples[1:],[],meta,cfg)['state']!='usable')
    long=SimpleNamespace(n_frames=500,fps=25,width=1920,height=1080)
    check('long video neutral',region_at(18,samples,[],long,cfg)['state']!='usable')
    check('known image switch indication',changed(signature(np.zeros((90,160,3),np.uint8)),signature(np.full((90,160,3),255,np.uint8)),cfg))
    check('stable image not changed',not changed(signature(np.zeros((90,160,3),np.uint8)),signature(np.zeros((90,160,3),np.uint8)),cfg))
    events=[dict(frame_id=18,x=300.,y=250.),dict(frame_id=18,x=1200.,y=800.)]
    selected,diag=select(events,samples,[],meta,cfg)
    check('outside negative evidence can reject',selected==events[:1])
    check('no coordinate movement',selected[0]==events[0])
    check('uncertain preserves entire B0',select(events,damaged,[],meta,cfg)[0]==events)
    check('no coarse rectangle fallback on uncertainty',all(p['spatial_score']==1 for p in select(events,damaged,[],meta,cfg)[1]['decisions']))
    off=dict(cfg,enabled=False)
    check('disabled selection exact',select(events,samples,[],meta,off)[0]==events)
    root=a.data_root;hist=root/'experiments/20261008_detector_foundation'
    receipt=load(hist/'analysis/result_receipt_full_v2.json')['files'];inputs={}
    def verified(p):
        assert sha(p)==receipt[p.relative_to(root).as_posix()]['sha256'];inputs[str(p)]=sha(p);return p
    expected=rows(verified(hist/'runs/full_v2/official_native_public/predictions.jsonl'))
    manifest=load(root/'participant/pingpang/public_data/manifest.json')['videos']
    empty=np.zeros((90,160,3),np.uint8);lifecycle=[]
    for m in manifest:
        vid=m['video_id'];track=rows(verified(hist/f'runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl'))
        vm=VideoMeta.from_entry(m)
        class Detector:
            def reset(self):self.count=0
            def detect(self,image,w,h):
                f=self.count;self.count+=1
                if not f:return None
                p=track[f-1]
                return dict(x=p['x'],y=p['y'],conf=p['confidence']) if p['visible'] else None
        class EmptySegmenter:
            def probability(self,rgb):return np.zeros((320,640),np.float32)
        for mode in ('disabled','missing_geometry'):
            s=E06();s.config=off if mode=='disabled' else cfg;s.det=Detector();s.segmenter=EmptySegmenter();s.reset(vm)
            result=[]
            for fid in range(vm.n_frames):
                result.extend(p.to_dict() for p in s.process_frame(empty,dict(frame_id=fid,width=vm.width,height=vm.height)))
            result.extend(p.to_dict() for p in s.finish_video(vm))
            check(vid+' '+mode+' exact lifecycle',result==[{k:p[k] for k in ('frame_id','x','y')} for p in expected if p['video_id']==vid])
            check(vid+' '+mode+' finish idempotent',s.finish_video(vm)==[])
            check(vid+' '+mode+' detector once per frame',s.det.count==vm.n_frames)
            s.reset(vm);check(vid+' '+mode+' reset clears state',not s.baseline and not s.images and not s.track and not s.cuts)
            lifecycle.append(dict(video_id=vid,mode=mode,output_count=len(result),exact=True))
    # Preserve official initial temporal-stack detections, including possible
    # frame-zero ball evidence; do not rely solely on cache's empty prefill.
    points=[dict(x=300.,y=y,conf=.9) for y in (100,120,100,90,100,130,100,80,100,110,90,70)]
    class PrefillDetector:
        def reset(self):self.count=0
        def detect(self,*args):p=points[self.count];self.count+=1;return p
    vm=VideoMeta(video_id='prefill',path='unused',angle='0度',fps=25,width=1920,height=1080,n_frames=len(points))
    out=[]
    for cls in (B0,E06):
        s=cls();s.det=PrefillDetector()
        if cls is E06:s.config=off
        s.reset(vm);events=[]
        for f in range(len(points)):events.extend(p.to_dict() for p in s.process_frame(empty,dict(frame_id=f,width=1920,height=1080)))
        events.extend(p.to_dict() for p in s.finish_video(vm));out.append(events)
    check('nonempty temporal prefill exact',out[0]==out[1] and bool(out[0]))
    result=dict(status='ok',exit_code=0,checks=checks,count=len(checks),lifecycle=lifecycle,verified_inputs=inputs,
                image_geometry_success=False,actual_detector_inference=False,prepare_tested=False,training_runs=0,server_access=False)
    (run/'checks.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (run/'exit_code.txt').write_text('0\n',encoding='utf8');print(json.dumps(dict(count=len(checks),lifecycle_runs=len(lifecycle))))


if __name__=='__main__':main()
