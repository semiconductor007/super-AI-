"""Full-run rescore plus original/candidate replay on the candidate's stream."""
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
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--scorer',type=Path,required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];v=exp/'versions/v001';task=v/'participant/pingpang'
    for rel,h in read(a.run/'received_identity.json').items():assert sha(a.run/rel)==h,rel
    for rel,h in read(v/'source_manifest.json')['sources'].items():assert sha(v/rel)==h,rel
    assert sha(a.scorer)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    public=task/'public_data';inputs=read(exp/'server_input_manifest.json')['files']
    for name in ('manifest.json','gt_public.jsonl'):assert sha(public/name)==inputs[name]
    spec=importlib.util.spec_from_file_location('full_release_score',a.scorer)
    sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    manifest=read(public/'manifest.json')['videos'];reports={};preds={}
    for arm in ('Combo_v001','Release_v001'):
        folder=a.run/arm;reports[arm]=sc.evaluate(public/'manifest.json',public/'gt_public.jsonl',folder/'predictions.jsonl',folder/'run_status.json')
        assert reports[arm]['performance']['complete_run_verified']
        write(folder/'public_score.json',reports[arm]);preds[arm]=rows(folder/'predictions.jsonl')
    sys.path.insert(0,str(task))
    from participant.e03_e06_v001.solution import Solution as Combo
    from participant.e05_local_v001.solution import Solution as Candidate,RecordingDetector
    from core.types import VideoMeta
    counterfactual={};receipts=[]
    for m in manifest:
        vid=m['video_id'];diag=read(a.run/'Release_v001/diagnostics'/f'{vid}_events.json');raw=diag['raw_detections']
        assert len(raw)==m['n_frames'] and [p['input_frame_id'] for p in raw]==list(range(m['n_frames']))
        def replay(candidate):
            class Detector:
                def reset(self):self.i=0
                def detect(self,*args):d=raw[self.i]['detection'];self.i+=1;return d
            class Table:
                def locate(self,*args):return None,dict(observations=diag['e06']['prior']['observations'])
            s=Candidate() if candidate else Combo();s.det=RecordingDetector(Detector()) if candidate else Detector()
            s.locator=Table();s.output=None;vm=VideoMeta.from_entry(m);s.reset(vm)
            for f in range(vm.n_frames):s.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=vm.width,height=vm.height))
            output=[p.to_dict() for p in s.finish_video(vm)];assert s.finish_video(vm)==[]
            return output
        before=replay(False);after=replay(True)
        assert before==diag['combo_final_original'],vid
        assert after==[{k:p[k] for k in ('frame_id','x','y')} for p in preds['Release_v001'] if p['video_id']==vid],vid
        assert all(p in after for p in before)
        counterfactual[vid]=before;receipts.append(dict(video_id=vid,baseline_exact=True,candidate_exact=True,original_outputs_all_preserved=True))
    gt=sc.load_events(public/'gt_public.jsonl',{m['video_id']:m for m in manifest},ground_truth=True)
    before_rows=[];changes=[];common_errors=[]
    for m in manifest:
        vid=m['video_id'];b=sc.score_events(counterfactual[vid],gt[vid]);before_rows.append(dict(video_id=vid,angle=m['angle'],**b))
        n=next(p for p in reports['Release_v001']['per_video'] if p['video_id']==vid)
        old={p['gt_line'] for p in b['matches']};new={p['gt_line'] for p in n['matches']}
        changes.append(dict(video_id=vid,gained=sorted(new-old),lost=sorted(old-new)))
        for line in old&new:
            bm=next(p for p in b['matches'] if p['gt_line']==line);nm=next(p for p in n['matches'] if p['gt_line']==line)
            common_errors.append(dict(video_id=vid,gt_line=line,before_px=bm['position_error_px'],after_px=nm['position_error_px']))
    angles=[dict(angle=angle,**sc.prf(**{k:sum(v[k] for v in before_rows if v['angle']==angle) for k in ('tp','fp','fn')})) for angle in sc.ANGLES]
    accuracy=sum(p['f1']*25 for p in angles)
    result=dict(scope='full15 local public rescore, reused development set; not hidden or independent',
        reports={k:dict(counts=r['aggregate_event_metrics'],scores=r['scores'],performance=r['performance'],per_angle=r['per_angle']) for k,r in reports.items()},
        paired_full_delta=reports['Release_v001']['scores']['total_out_of_100']-reports['Combo_v001']['scores']['total_out_of_100'],
        same_forward_baseline=dict(per_video=before_rows,per_angle=angles,accuracy_out_of_75=accuracy,FPS=None),
        same_forward_delta_accuracy=reports['Release_v001']['scores']['accuracy_out_of_75']-accuracy,
        same_forward_verified=receipts,gains_losses=changes,common_matched_errors=common_errors,
        training_runs=0,full_inference_runs=2,shared_default_changed=False)
    write(a.run/'full_comparison.json',result)
    print(json.dumps({k:result[k] for k in ('paired_full_delta','same_forward_delta_accuracy')},ensure_ascii=False))


if __name__=='__main__':main()
