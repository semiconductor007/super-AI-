"""Verify the new combined entry on sequential videos with one instance."""
import importlib.util,json,sys,types,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return list(map(json.loads,p.read_text(encoding='utf-8').splitlines()))
def main():
    path=EXP/'analysis/reuse_check.json'
    if path.exists():raise ValueError('Refuse overwrite')
    task=EXP/'versions/v001/participant/pingpang';sys.path.insert(0,str(task))
    stub=types.ModuleType('participant.ball_detector');stub.BallDetector=lambda *a,**k:None
    sys.modules['participant.ball_detector']=stub
    from participant.e03_e06_v001.solution import Solution
    from participant.e03_e06_v001.supplement import supplement
    from core.types import VideoMeta
    preds=rows(EXP/'runs/fixed_v001/B0_R12_supplement_E06_v001/predictions.jsonl')
    cache=ROOT/'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics'
    receipt=load(ROOT/'experiments/20261008_detector_foundation/analysis/result_receipt_full_v2.json')['files']
    s=Solution();results=[]
    class Frame:
        def copy(self):return self
    for m in load(task/'public_data/manifest.json')['videos']:
        vid=m['video_id'];meta=VideoMeta.from_entry(m);tp=cache/f'{vid}_track.jsonl';ep=cache/f'{vid}_events.json'
        for p in (tp,ep):assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt[p.relative_to(ROOT).as_posix()]['sha256']
        track=rows(tp);table=load(ep)['diagnostics']['table']
        class Detector:
            def reset(self):self.calls=0
            def detect(self,*args):
                f=self.calls;self.calls+=1
                if not f:return None
                p=track[f-1];return dict(x=p['x'],y=p['y'],conf=p['confidence']) if p['visible'] else None
        class Locator:
            def locate(self,frames):assert len(frames)==3;return None,table
        s.det=Detector();s.locator=Locator();s.reset(meta);assert s.observations==[] and s.baseline==[]
        for f in range(meta.n_frames):s.process_frame(Frame(),dict(frame_id=f,width=meta.width,height=meta.height,pts=f/meta.fps))
        actual=[dict(video_id=vid,**p.to_dict()) for p in s.finish_video(meta)]
        assert actual==[p for p in preds if p['video_id']==vid]
        assert s.finish_video(meta)==[] and s.det.calls==meta.n_frames
        results.append(dict(video_id=vid,provided_PTS_exact=True,reset_exact=True))
    # A rejected original event still blocks supplement selection; no early filtering.
    baseline=[dict(frame_id=10,x=1.,y=2.)]
    combined,added=supplement(baseline,[dict(frame_id=19,x=3.,y=4.),dict(frame_id=20,x=5.,y=6.)])
    assert [p['frame_id'] for p in combined]==[10,20] and len(added)==1
    result=dict(status='ok',sequential_instance_videos=15,checks=results,exact_gap_boundary_and_original_blocking=True,
                prepare_tested=False,model_forwards=0,source_manifest_sha256=hashlib.sha256((EXP/'versions/v001/source_manifest.json').read_bytes()).hexdigest(),
                script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print('15 sequential videos with provided PTS match; reset, finish and gap boundary passed')
if __name__=='__main__':main()
