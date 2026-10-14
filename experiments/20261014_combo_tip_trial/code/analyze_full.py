"""Score paired full outputs and isolate the effect on one detector stream."""
import argparse
import importlib.util
import json
import hashlib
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
    exp=Path(__file__).resolve().parents[1];task=exp/'versions/v001/participant/pingpang'
    assert sha(a.scorer)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    for rel,h in read(a.run/'received_identity.json').items():assert sha(a.run/rel)==h,rel
    spec=importlib.util.spec_from_file_location('frozen_score',a.scorer);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    public=task/'public_data';manifest=read(public/'manifest.json')['videos']
    lock=read(exp/'server_input_manifest.json')['files']
    assert sha(public/'manifest.json')==lock['manifest.json']
    assert sha(public/'gt_public.jsonl')==lock['gt_public.jsonl']
    reports={};preds={}
    for arm in ('Combo_v001','Tip_v001'):
        folder=a.run/arm;reports[arm]=sc.evaluate(public/'manifest.json',public/'gt_public.jsonl',folder/'predictions.jsonl',folder/'run_status.json')
        assert reports[arm]['performance']['complete_run_verified']
        write(folder/'public_score.json',reports[arm]);preds[arm]=rows(folder/'predictions.jsonl')
    # Diagnostic baseline and corrected replay use Tip's identical raw detector
    # observations and identical table observations. This isolates decoding.
    sys.path.insert(0,str(task))
    from participant.e03_e06_v001.solution import Solution
    from core.types import VideoMeta
    counterfactual=[];same_forward=[]
    for meta in manifest:
        vid=meta['video_id'];diagnostic=read(a.run/'Tip_v001/diagnostics'/f'{vid}_events.json')
        tip=read(a.run/'Tip_v001/diagnostics'/f'{vid}_tip.json')
        raw=tip['raw_detections'];assert len(raw)==meta['n_frames']
        assert [r['input_frame_id'] for r in raw]==list(range(meta['n_frames']))
        chosen={r['frame_id']:r['chosen'] for r in tip['decisions'] if r['chosen'] is not None}
        def replay(corrected):
            class Detector:
                def reset(self):self.i=0
                def detect(self,*args):
                    r=raw[self.i];self.i+=1
                    return chosen.get(r['observed_frame_id'],r['detection']) if corrected else r['detection']
            class Table:
                def locate(self,*args):return None,dict(observations=diagnostic['e06']['prior']['observations'])
            sol=Solution();sol.det=Detector();sol.locator=Table();sol.output=None
            vm=VideoMeta.from_entry(meta);sol.reset(vm)
            for f in range(vm.n_frames):sol.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=vm.width,height=vm.height))
            return [dict(video_id=vid,**p.to_dict()) for p in sol.finish_video(vm)]
        corrected=replay(True);baseline=replay(False)
        expected=[p for p in preds['Tip_v001'] if p['video_id']==vid]
        assert corrected==expected,vid
        counterfactual.extend(baseline);same_forward.append(dict(video_id=vid,corrected_outputs_exact=True,frames=len(raw)))
    # Store cache predictions separately. Actual Tip run status does not belong
    # to this counterfactual, so only event accuracy is computed.
    gt=sc.load_events(public/'gt_public.jsonl',{v['video_id']:v for v in manifest},ground_truth=True)
    accuracy=[];changes=[]
    for m in manifest:
        vid=m['video_id'];before=sc.score_events([p for p in counterfactual if p['video_id']==vid],gt[vid])
        after=next(v for v in reports['Tip_v001']['per_video'] if v['video_id']==vid)
        old_ids={p['gt_line'] for p in before['matches']};new_ids={p['gt_line'] for p in after['matches']}
        accuracy.append(dict(video_id=vid,angle=m['angle'],**before))
        changes.append(dict(video_id=vid,gained=sorted(new_ids-old_ids),lost=sorted(old_ids-new_ids)))
    angles=[dict(angle=angle,**sc.prf(**{k:sum(v[k] for v in accuracy if v['angle']==angle) for k in ('tp','fp','fn')})) for angle in sc.ANGLES]
    base_points=sum(v['f1']*25 for v in angles)
    result=dict(scope='reused public15 local rescore; not hidden or independent',
        reports={arm:dict(counts=r['aggregate_event_metrics'],scores=r['scores'],performance=r['performance'],per_angle=r['per_angle']) for arm,r in reports.items()},
        paired_full_delta=reports['Tip_v001']['scores']['total_out_of_100']-reports['Combo_v001']['scores']['total_out_of_100'],
        same_forward_baseline=dict(per_video=accuracy,per_angle=angles,accuracy_out_of_75=base_points,FPS=None),
        same_forward_delta_accuracy=reports['Tip_v001']['scores']['accuracy_out_of_75']-base_points,
        same_forward_verified=same_forward,same_forward_gains_losses=changes,
        candidate_selected=False,training_runs=0,full_inference_runs=2)
    write(a.run/'full_comparison.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('reports','same_forward_baseline','same_forward_verified','same_forward_gains_losses')},ensure_ascii=False))

if __name__=='__main__':main()
