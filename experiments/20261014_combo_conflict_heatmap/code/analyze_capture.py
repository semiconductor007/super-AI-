"""Validate received real heatmaps and quantify endpoint opportunities.

Labels are used only for offline descriptions/oracles; no candidate is selected.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import sys
from collections import Counter
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def rows(p):return [json.loads(s) for s in p.read_text(encoding='utf-8').splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def distance(p,g):return math.hypot(p['x']-g['x'],p['y']-g['y'])

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--capture-run',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();assert not a.output.exists()
    exp=Path(__file__).resolve().parents[1];parent=a.workspace/'experiments/20261013_e03_e06_combo'
    capture=a.capture_run/'capture';status=read(a.capture_run/'batch_status.json');receipt=read(capture/'capture_receipt.json')
    assert status['status']==receipt['status']=='ok'
    assert sha(capture/'capture_receipt.json')==status['capture_receipt_sha256']
    assert sha(a.capture_run/'capture_evidence.tar.gz')==status['evidence_sha256']
    for rel,h in receipt['raw_files'].items():assert sha(capture/rel)==h,rel
    assert len(receipt['raw_files'])==702
    # Use the actual frozen lifecycle with captured detections, and only reuse
    # the same-input table observations. This is cache replay, never full FPS.
    task=parent/'versions/v001/participant/pingpang';source=read(parent/'versions/v001/source_manifest.json')['sources']
    for rel,h in source.items():
        if rel.startswith('participant/pingpang/participant/') and not '/weights/' in rel:
            assert sha(parent/'versions/v001'/rel)==h,rel
    sys.path.insert(0,str(task))
    from participant.e03_e06_v001.solution import Solution
    from core.types import VideoMeta
    from shape_diagnostics import analyze_heatmap
    public=task/'public_data';manifest=read(public/'manifest.json')['videos'];gt=rows(public/'gt_public.jsonl')
    score_path=a.workspace/'experiments/blurball_20260929/code/scoring/score.py'
    if not score_path.exists():
        score_path=Path(r'C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\annotation-interval-20261003/experiments/blurball_20260929/code/scoring/score.py')
    assert sha(score_path)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    spec=importlib.util.spec_from_file_location('diagnostic_score',score_path)
    scoring=importlib.util.module_from_spec(spec);spec.loader.exec_module(scoring)
    input_lock=read(parent/'server_input_manifest.json')['files']
    assert sha(public/'manifest.json')==input_lock['manifest.json']
    assert sha(public/'gt_public.jsonl')==input_lock['gt_public.jsonl']
    old_predictions=rows(parent/'runs/full_v001/Combo_v001/predictions.jsonl')
    result=dict(scope='targeted four-video reused public diagnostics; no trained candidate',
                same_engine_as_parent=receipt['same_engine_as_parent'],raw_heatmaps_verified=702,
                real_center_frames=698,baseline_replay=[],gt_observations=[],event_observations=[],
                component_counts={},formal_fps=None,training_runs=0,new_model_forwards=0)
    a.output.mkdir(parents=True)
    for summary in receipt['summaries']:
        vid=summary['video_id'];meta=next(v for v in manifest if v['video_id']==vid)
        data=rows(capture/vid/'diagnostics.jsonl');assert len(data)==meta['n_frames']
        assert [r['input_frame_id'] for r in data]==list(range(meta['n_frames']))
        old=read(parent/'runs/full_v001/Combo_v001/diagnostics'/f'{vid}_events.json')
        class RecordedDetector:
            def reset(self):self.i=0
            def detect(self,*args):
                value=data[self.i]['official_detection'];self.i+=1;return value
        class RecordedTable:
            def locate(self,*args):return None,dict(observations=old['e06']['prior']['observations'])
        sol=Solution();sol.det=RecordedDetector();sol.locator=RecordedTable();sol.output=None
        vm=VideoMeta.from_entry(meta);sol.reset(vm)
        for fid in range(vm.n_frames):
            sol.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=fid,width=vm.width,height=vm.height))
        emitted=[p.to_dict() for p in sol.finish_video(vm)]
        expected=[{k:p[k] for k in ('frame_id','x','y')} for p in old_predictions if p['video_id']==vid]
        centers_equal=sol.event_diagnostics['e03']['centers']==old['e03']['centers']
        exact=emitted==expected
        comparable={p['frame_id']:p for p in old['e03']['centers'] if 'x' in p}
        deltas=[distance(p,comparable[p['frame_id']]) for p in sol.event_diagnostics['e03']['centers']
                if 'x' in p and p['frame_id'] in comparable]
        counts=lambda points:{k:v for k,v in scoring.score_events(points,[g for g in gt if g['video_id']==vid]).items() if k in ('tp','fp','fn')}
        result['baseline_replay'].append(dict(video_id=vid,exact=exact,e03_centers_exact=centers_equal,
            predictions=len(emitted),table_observations_reused=True,actual_lifecycle=True,
            final_frame_ids_equal=[p['frame_id'] for p in emitted]==[p['frame_id'] for p in expected],
            old_event_counts=counts(expected),fresh_event_counts=counts(emitted),
            shared_supported_centers=len(deltas),max_center_delta_px=max(deltas,default=None)))
        if not exact or not centers_equal:
            write(a.output/f'{vid}_replay_mismatch.json',dict(emitted=emitted,expected=expected,
                new_centers=sol.event_diagnostics['e03']['centers'],old_centers=old['e03']['centers'],
                new_time_source=sol.event_diagnostics['timestamp_source'],old_time_source=old['timestamp_source']))
            # Establish a fresh same-input cache baseline rather than compare
            # endpoint variants against the nonidentical historical numbers.
        write(a.output/f'{vid}_baseline_replay.json',sol.event_diagnostics)
        result['component_counts'][vid]=dict(Counter(r['component_count'] for r in data[1:]))
        for g in gt:
            if g['video_id']!=vid or not g['valid']:continue
            f=g['frame_id'];r=data[f+1] if f+1<len(data) else None
            rec=dict(video_id=vid,angle=meta['angle'],frame_id=f,gt=dict(x=g['x'],y=g['y']),
                     heat_available=r is not None,single_component=False)
            if r is not None:
                det=r['official_detection'];rec['confidence']=None if det is None else det['conf']
                rec['centroid_distance_px']=None if det is None else distance(det,g)
                rec['component_count']=r['component_count']
                if r['component_count']==1:
                    c=r['components'][0];rec.update(single_component=True,principal_ratio=c['principal_ratio'],
                        projection_span_heat_px=c['projection_max']-c['projection_min'],line_fit_residual=c['line_fit_residual'])
                    for side in ['min','max']:
                        point=dict(x=c[f'orig_endpoint_{side}_x'],y=c[f'orig_endpoint_{side}_y'])
                        rec[f'endpoint_{side}']=point;rec[f'endpoint_{side}_distance_px']=distance(point,g)
                    rec['oracle_better_endpoint_distance_px']=min(rec['endpoint_min_distance_px'],rec['endpoint_max_distance_px'])
                    rec['oracle_worse_endpoint_distance_px']=max(rec['endpoint_min_distance_px'],rec['endpoint_max_distance_px'])
            result['gt_observations'].append(rec)
        for p in expected:
            r=data[p['frame_id']+1];valid=[g for g in gt if g['video_id']==vid and g['valid'] and abs(g['frame_id']-p['frame_id'])<=1]
            info=dict(video_id=vid,frame_id=p['frame_id'],output=p,component_count=r['component_count'],
                      has_valid_gt_time_near=bool(valid),centroid_distance_to_nearest_time_gt=None if not valid else min(distance(p,g) for g in valid))
            if r['component_count']==1:
                c=r['components'][0]
                info['principal_ratio']=c['principal_ratio'];info['projection_span_heat_px']=c['projection_max']-c['projection_min']
                info['endpoints']={side:dict(x=c[f'orig_endpoint_{side}_x'],y=c[f'orig_endpoint_{side}_y']) for side in ['min','max']}
                if valid:info['nearest_gt_endpoint_distances']={side:min(distance(q,g) for g in valid) for side,q in info['endpoints'].items()}
            result['event_observations'].append(info)
    gtrows=result['gt_observations'];eligible=[r for r in gtrows if r.get('single_component') and (r.get('confidence') or 0)>=.75]
    result['gt_summary']=dict(valid_gt=len(gtrows),heat_available=sum(r['heat_available'] for r in gtrows),
        eligible_single_component_conf075=len(eligible),
        centroid_within_50=sum(r['centroid_distance_px']<=50 for r in eligible),
        oracle_better_end_within_50=sum(r['oracle_better_endpoint_distance_px']<=50 for r in eligible),
        both_ends_within_50=sum(r['oracle_worse_endpoint_distance_px']<=50 for r in eligible),
        oracle_end_repairs_center=sum(r['centroid_distance_px']>50 and r['oracle_better_endpoint_distance_px']<=50 for r in eligible),
        oracle_end_can_break_center=sum(r['centroid_distance_px']<=50 and r['oracle_worse_endpoint_distance_px']>50 for r in eligible))
    result['interpretation']='Endpoint oracle picks using GT and is not an algorithm score. '
    result['interpretation']+='No line-shape threshold or endpoint direction rule selected; includes near-round small regions. '
    result['interpretation']+='GT-frame distances are observations, not complete event P/R/F1. Cached table priors are not rerun GPU measurements.'
    result['historical_centers_exact']=all(v['e03_centers_exact'] for v in result['baseline_replay'])
    result['historical_event_frames_exact']=all(v['final_frame_ids_equal'] for v in result['baseline_replay'])
    result['fresh_baseline_established']=True
    write(a.output/'heatmap_summary.json',result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('gt_observations','event_observations')},ensure_ascii=False))

if __name__=='__main__':main()
