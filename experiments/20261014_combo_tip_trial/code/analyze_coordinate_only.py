"""Preplanned C1 counterfactual on the full Tip run's identical raw inputs."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--scorer',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists()
    for rel,h in read(a.run/'received_identity.json').items():assert sha(a.run/rel)==h,rel
    assert sha(a.scorer)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    spec=importlib.util.spec_from_file_location('coordinate_score',a.scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    task=Path(__file__).resolve().parents[1]/'versions/v001/participant/pingpang'
    sys.path.insert(0,str(task));from participant.e03_e06_v001.solution import Solution
    from core.types import VideoMeta
    manifest=read(task/'public_data/manifest.json')['videos']
    labels=sc.load_events(task/'public_data/gt_public.jsonl',{m['video_id']:m for m in manifest},ground_truth=True)
    control=read(a.run/'full_comparison.json')['same_forward_baseline']
    scores=[];changes=[];coordinate_changes=[];errors=[];baseline_outputs={};post_outputs={}
    for meta in manifest:
        vid=meta['video_id'];d=read(a.run/'Tip_v001/diagnostics'/f'{vid}_events.json')
        tip=read(a.run/'Tip_v001/diagnostics'/f'{vid}_tip.json');raw=tip['raw_detections']
        chosen={r['frame_id']:r['chosen'] for r in tip['decisions'] if r['chosen'] is not None}
        class Detector:
            def reset(self):self.i=0
            def detect(self,*args):r=raw[self.i];self.i+=1;return r['detection']
        class Table:
            def locate(self,*args):return None,dict(observations=d['e06']['prior']['observations'])
        sol=Solution();sol.det=Detector();sol.locator=Table();sol.output=None
        vm=VideoMeta.from_entry(meta);sol.reset(vm)
        for f in range(vm.n_frames):sol.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=vm.width,height=vm.height))
        baseline=[p.to_dict() for p in sol.finish_video(vm)]
        corrected=[dict(p,**({k:chosen[p['frame_id']][k] for k in ('x','y')} if p['frame_id'] in chosen else {})) for p in baseline]
        assert [p['frame_id'] for p in corrected]==[p['frame_id'] for p in baseline]
        before=sc.score_events(baseline,labels[vid]);after=sc.score_events(corrected,labels[vid])
        expected=next(v for v in control['per_video'] if v['video_id']==vid)
        assert all(before[k]==expected[k] for k in ('tp','fp','fn'))
        before_ids={p['gt_line'] for p in before['matches']};after_ids={p['gt_line'] for p in after['matches']}
        changes.append(dict(video_id=vid,gained=sorted(after_ids-before_ids),lost=sorted(before_ids-after_ids)))
        scores.append(dict(video_id=vid,angle=meta['angle'],**after))
        baseline_outputs[vid]=baseline;post_outputs[vid]=corrected
        for p,q in zip(baseline,corrected):
            if p!=q:coordinate_changes.append(dict(video_id=vid,frame_id=p['frame_id'],original=p,corrected=q))
        common=before_ids&after_ids
        for line in sorted(common):
            b=next(p for p in before['matches'] if p['gt_line']==line);n=next(p for p in after['matches'] if p['gt_line']==line)
            errors.append(dict(video_id=vid,gt_line=line,before_px=b['position_error_px'],after_px=n['position_error_px']))
    angles=[dict(angle=angle,**sc.prf(**{k:sum(v[k] for v in scores if v['angle']==angle) for k in ('tp','fp','fn')})) for angle in sc.ANGLES]
    accuracy=sum(v['f1']*25 for v in angles)
    result=dict(scope='preplanned C1, full15 same-forward cache counterfactual; no formal C1 run',
        baseline_accuracy=control['accuracy_out_of_75'],accuracy_out_of_75=accuracy,delta_accuracy=accuracy-control['accuracy_out_of_75'],
        counts={k:sum(v[k] for v in scores) for k in ('tp','fp','fn')},per_angle=angles,per_video=scores,
        gains_losses=changes,coordinate_changes=coordinate_changes,common_matched_errors=errors,
        all_event_frames_preserved=True,FPS=None,training_runs=0,model_forwards=0,
        no_new_parameter_search=True,labels_used_for_selection=False,baseline_outputs=baseline_outputs,post_outputs=post_outputs,
        analysis_sha256=sha(Path(__file__)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k in ('scope','counts','accuracy_out_of_75','delta_accuracy','gains_losses')},ensure_ascii=False))

if __name__=='__main__':main()
