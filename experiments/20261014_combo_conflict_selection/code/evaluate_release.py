"""Build all fixed-rule outputs before loading public labels for scoring."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
import numpy as np
from local_release import release


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p, v): p.write_text(json.dumps(v, ensure_ascii=False, indent=2)+'\n', encoding='utf-8', newline='\n')


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--scorer', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a=ap.parse_args();assert not a.output.exists()
    exp=Path(__file__).resolve().parents[1]
    frozen=read(exp/'analysis/rule_lock.json')
    for rel,h in frozen['files'].items():assert sha(exp/rel)==h,rel
    parent=a.workspace/'experiments/20261014_combo_tip_trial'
    run=parent/'runs/full_v001';task=parent/'versions/v001/participant/pingpang'
    for rel,h in read(run/'received_identity.json').items():assert sha(run/rel)==h,rel
    source=read(parent/'versions/v001/source_manifest.json')['sources']
    for rel,h in source.items():assert sha(parent/'versions/v001'/rel)==h,rel
    assert sha(a.scorer)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    public=task/'public_data';inputs=read(parent/'server_input_manifest.json')['files']
    for name in ('manifest.json','gt_public.jsonl'):assert sha(public/name)==inputs[name]
    manifest=read(public/'manifest.json')['videos']
    sys.path.insert(0,str(task))
    from participant.e03_e06_v001.solution import Solution
    from participant.e06_v001.prior import select
    from core.types import VideoMeta
    previous=a.workspace/'experiments/20261014_combo_tip_trial/runs/coordinate_only_v001/comparison.json'
    expected=read(previous)['baseline_outputs']
    baseline={};predictions={};decisions={};baseline_diagnostics={}
    solution=Solution()
    for m in manifest:
        vid=m['video_id'];raw=read(run/'Tip_v001/diagnostics'/f'{vid}_tip.json')['raw_detections']
        old=read(run/'Tip_v001/diagnostics'/f'{vid}_events.json')
        assert len(raw)==m['n_frames']
        assert [p['input_frame_id'] for p in raw]==list(range(m['n_frames']))
        class Detector:
            def reset(self):self.i=0
            def detect(self,*args):p=raw[self.i];self.i+=1;return p['detection']
        class Table:
            def locate(self,*args):return None,dict(observations=old['e06']['prior']['observations'])
        solution.det=Detector();solution.locator=Table();solution.output=None
        vm=VideoMeta.from_entry(m);solution.reset(vm)
        for f in range(vm.n_frames):
            solution.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=vm.width,height=vm.height))
        baseline[vid]=[p.to_dict() for p in solution.finish_video(vm)]
        assert baseline[vid]==expected[vid],vid
        assert solution.finish_video(vm)==[]
        diag=solution.event_diagnostics;baseline_diagnostics[vid]=diag
        def keep(p):return bool(select([p],diag['e06']['prior'],solution.config)[0])
        predictions[vid],decisions[vid]=release(baseline[vid],diag['e03']['candidates'],solution.observations,keep)
        assert all(p in predictions[vid] for p in baseline[vid])
    a.output.mkdir(parents=True)
    # Commit to the outputs before reading GT, no parameter adaptation below.
    write(a.output/'predictions.json',predictions)
    write(a.output/'baseline_predictions.json',baseline)
    write(a.output/'decisions.json',decisions)
    write(a.output/'baseline_diagnostics.json',baseline_diagnostics)
    spec=importlib.util.spec_from_file_location('release_score',a.scorer)
    sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    labels=sc.load_events(public/'gt_public.jsonl',{m['video_id']:m for m in manifest},ground_truth=True)
    reports={}
    for name,pred in [('C0',baseline),('local_release_v001',predictions)]:
        rows=[dict(video_id=m['video_id'],angle=m['angle'],**sc.score_events(pred[m['video_id']],labels[m['video_id']])) for m in manifest]
        angles=[dict(angle=angle,**sc.prf(**{k:sum(v[k] for v in rows if v['angle']==angle) for k in ('tp','fp','fn')})) for angle in sc.ANGLES]
        reports[name]=dict(per_video=rows,per_angle=angles,counts={k:sum(v[k] for v in rows) for k in ('tp','fp','fn')},
                          accuracy_out_of_75=sum(v['f1']*25 for v in angles))
    changes=[];common_errors=[]
    for m in manifest:
        vid=m['video_id'];b=next(v for v in reports['C0']['per_video'] if v['video_id']==vid)
        n=next(v for v in reports['local_release_v001']['per_video'] if v['video_id']==vid)
        old_ids={p['gt_line'] for p in b['matches']};new_ids={p['gt_line'] for p in n['matches']}
        changes.append(dict(video_id=vid,gained=sorted(new_ids-old_ids),lost=sorted(old_ids-new_ids)))
        for line in sorted(old_ids&new_ids):
            bm=next(p for p in b['matches'] if p['gt_line']==line);nm=next(p for p in n['matches'] if p['gt_line']==line)
            common_errors.append(dict(video_id=vid,gt_line=line,before=bm['position_error_px'],after=nm['position_error_px']))
    delta=reports['local_release_v001']['accuracy_out_of_75']-reports['C0']['accuracy_out_of_75']
    b45=next(p for p in reports['C0']['per_angle'] if p['angle']=='45度')['f1']
    n45=next(p for p in reports['local_release_v001']['per_angle'] if p['angle']=='45度')['f1']
    passed=delta>0 and not any(v['lost'] for v in changes) and n45>=b45
    result=dict(scope='same-forward cached full public15; reused development set, not independent',
        reports=reports,delta_accuracy=delta,gains_losses=changes,common_matched_errors=common_errors,
        cached_candidate_passed=passed,baseline_exact_videos=len(manifest),old_outputs_all_preserved=True,
        additions={v:d['additions'] for v,d in decisions.items()},
        received_raw_hashes_verified=len(read(run/'received_identity.json')),runtime_sources_verified=len(source),
        protocol_sha256=sha(exp/'protocol.json'),prediction_sha256=sha(a.output/'predictions.json'),
        input_raw_identity_sha256=sha(run/'received_identity.json'),previous_counterfactual_sha256=sha(previous),
        training_runs=0,model_forwards=0,full_inference_runs=0,FPS=None,no_parameter_search=True)
    write(a.output/'comparison.json',result)
    print(json.dumps({k:v for k,v in result.items() if k in ('delta_accuracy','cached_candidate_passed','gains_losses')},ensure_ascii=False))
    for name,r in reports.items():print(name,r['counts'],r['accuracy_out_of_75'])


if __name__=='__main__':main()
