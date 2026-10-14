"""One development-only incoming-direction endpoint probe, three cached arms.

Parameters fixed once before scoring this probe; chosen after heatmap inspection
on already reused public data. No claim of held-out selection or official FPS.
"""
import argparse
import copy
import importlib.util
import json
import math
import sys
from pathlib import Path
import numpy as np

CONFIG=dict(min_principal_ratio=.9,min_span_heat_pixels=6.,min_direction_cosine=.8,
            max_neighbor_gap_frames=2,confidence_threshold=.75,single_component_only=True)
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

def select_tips(data,meta):
    previous=None;selected={};decisions=[]
    for r in data[1:]:
        det=r['official_detection'];f=r['heat_target_frame_id']
        if det is None or det['conf']<CONFIG['confidence_threshold']:continue
        chosen=None;reason='fallback';cosine=None
        if previous is not None and f-previous[0]<=CONFIG['max_neighbor_gap_frames'] and r['component_count']==1:
            c=r['components'][0];span=c['projection_max']-c['projection_min']
            dx=det['x']-previous[1]['x'];dy=det['y']-previous[1]['y']
            ax=c['axis_x']*meta['width']/512;ay=c['axis_y']*meta['height']/288
            norm=math.hypot(dx,dy)*math.hypot(ax,ay)
            dot=dx*ax+dy*ay
            cosine=abs(dot)/norm if norm else 0
            if c['principal_ratio']>=CONFIG['min_principal_ratio'] and span>=CONFIG['min_span_heat_pixels'] and cosine>=CONFIG['min_direction_cosine']:
                side='max' if dot>0 else 'min'
                chosen=dict(x=c[f'orig_endpoint_{side}_x'],y=c[f'orig_endpoint_{side}_y'],conf=det['conf'])
                reason='incoming_direction_'+side
                selected[f]=chosen
        decisions.append(dict(frame_id=f,reason=reason,direction_cosine=cosine,chosen=chosen,original=det))
        previous=(f,det)
    return selected,decisions

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--capture',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists();a.output.mkdir(parents=True)
    parent=a.workspace/'experiments/20261013_e03_e06_combo';task=parent/'versions/v001/participant/pingpang'
    sys.path.insert(0,str(task));from participant.e03_e06_v001.solution import Solution
    from core.types import VideoMeta
    scorer_path=Path(r'C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\annotation-interval-20261003/experiments/blurball_20260929/code/scoring/score.py')
    spec=importlib.util.spec_from_file_location('tip_score',scorer_path);sc=importlib.util.module_from_spec(spec);spec.loader.exec_module(sc)
    manifest=read(task/'public_data/manifest.json')['videos'];gt=rows(task/'public_data/gt_public.jsonl')
    receipt=read(a.capture/'capture_receipt.json');assert receipt['status']=='ok'
    result=dict(scope='one fixed four-video public development cache probe; not full15',config=CONFIG,
                labels_used_for_endpoint_selection=False,GT_used_for_metrics_only=True,arm_results={},
                candidate_module_implemented=False,FPS=None,training_runs=0,model_forwards=0,
                table_observations_reused=True,decisions={})
    all_outputs={name:{} for name in ('C0_fresh','C1_output_only','C2_trajectory')}
    for summary in receipt['summaries']:
        vid=summary['video_id'];meta=next(v for v in manifest if v['video_id']==vid)
        data=rows(a.capture/vid/'diagnostics.jsonl');tips,decisions=select_tips(data,meta);result['decisions'][vid]=decisions
        old=read(parent/'runs/full_v001/Combo_v001/diagnostics'/f'{vid}_events.json')
        def replay(new_data):
            class Detector:
                def reset(self):self.i=0
                def detect(self,*args):value=new_data[self.i]['official_detection'];self.i+=1;return value
            class Table:
                def locate(self,*args):return None,dict(observations=old['e06']['prior']['observations'])
            sol=Solution();sol.det=Detector();sol.locator=Table();sol.output=None
            vm=VideoMeta.from_entry(meta);sol.reset(vm)
            for f in range(vm.n_frames):sol.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=vm.width,height=vm.height))
            return [p.to_dict() for p in sol.finish_video(vm)]
        baseline=replay(data);post=[]
        for p in baseline:
            q=dict(p)
            if p['frame_id'] in tips:q.update({k:tips[p['frame_id']][k] for k in ('x','y')})
            post.append(q)
        assert [p['frame_id'] for p in baseline]==[p['frame_id'] for p in post]
        altered=copy.deepcopy(data)
        for r in altered[1:]:
            if r['heat_target_frame_id'] in tips:r['official_detection']=tips[r['heat_target_frame_id']]
        outputs=dict(C0_fresh=baseline,C1_output_only=post,C2_trajectory=replay(altered))
        for name,points in outputs.items():all_outputs[name][vid]=points
    # All arms are generated before loading any GT into selection/matching.
    for name,outputs in all_outputs.items():
        scores=[]
        for vid,predictions in outputs.items():
            labels=[dict(g,_line=i+1) for i,g in enumerate(gt) if g['video_id']==vid]
            metric=sc.score_events(predictions,labels)
            scores.append(dict(video_id=vid,angle=next(v['angle'] for v in manifest if v['video_id']==vid),**metric))
        angles=[dict(angle=angle,**sc.prf(**{k:sum(v[k] for v in scores if v['angle']==angle) for k in ('tp','fp','fn')})) for angle in sc.ANGLES]
        result['arm_results'][name]=dict(counts={k:sum(v[k] for v in scores) for k in ('tp','fp','fn')},
            targeted_angle_sum=sum(v['f1']*25 for v in angles),per_angle=angles,per_video=scores)
    result['gains_losses']={}
    baseline={v['video_id']:v for v in result['arm_results']['C0_fresh']['per_video']}
    for arm in ('C1_output_only','C2_trajectory'):
        changes=[]
        for v in result['arm_results'][arm]['per_video']:
            old={p['gt_line'] for p in baseline[v['video_id']]['matches']};new={p['gt_line'] for p in v['matches']}
            changes.append(dict(video_id=v['video_id'],gained=sorted(new-old),lost=sorted(old-new)))
        result['gains_losses'][arm]=changes
    result['outputs']=all_outputs
    write(a.output/'tip_probe.json',result)
    print(json.dumps({name:r['counts'] for name,r in result['arm_results'].items()}))
    print(json.dumps(result['gains_losses'],ensure_ascii=False))

if __name__=='__main__':main()
