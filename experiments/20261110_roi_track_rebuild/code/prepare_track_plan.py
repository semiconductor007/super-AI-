"""Seal development121 short weak spans and the original ninety full controls.

Only JSON and media hashes are read. No labels, model calls or media decoding.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time

sys.dont_write_bytecode=True
EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
OLD=ROOT/'experiments/20261110_selective_ball_recheck'
ASSOCIATION=EXP/'versions/v001/participant/pingpang/participant/roi_track_v001/association.py'


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def prepare(output):
    if output.exists():
        raise FileExistsError('Refusing to overwrite a sealed plan run')
    started=time.perf_counter()
    old=module('roi_track_existing_prepare',OLD/'code/prepare_probe.py')
    association=module('roi_track_frozen_association',ASSOCIATION)
    selector=module('roi_track_existing_channel_selector',old.SELECTOR)
    config=association.CONFIG
    allowed=set(old.read(old.ALLOW)['video_ids'])
    if len(allowed)!=121:
        raise ValueError('Expected development121 only')
    videos={v['clip_id']:v for v in old.read(old.RESERVOIR/'runtime/videos.json')['clips']}
    observations=old.grouped(old.RESERVOIR/'runtime/observations.jsonl',allowed)
    channels=old.grouped(old.CHANNELS,allowed)
    folds=old.read(old.RESERVOIR/'splits/lofo_by_video.json')['folds']
    family={vid:f['held_out_family'] for f in folds for vid in f['held_out_video_ids']}
    if set(videos)!=allowed or set(family)!=allowed or len(folds)!=10:
        raise ValueError('Development/source membership mismatch')
    segments,cases,exclusions=[],[],[]
    for vid in sorted(allowed):
        video=videos[vid];pts=video['pts_seconds'];n=video['frame_count']
        augmented,_=selector.replace_observations(video,observations[vid],channels[vid])
        detections={r['native_frame']:r['detection'] for r in augmented if not r['center_is_padding']}
        f=0
        while f<n-1:
            if old.reliable(detections[f]):
                f+=1;continue
            start=f
            while f<n-1 and not old.reliable(detections[f]):
                f+=1
            end=f-1;left=start-1;right=end+1
            reason=None
            if left<1 or right>n-3:
                reason='boundary_without_real_triplets'
            elif pts[right]-pts[left]>config['maximum_gap_seconds']+1e-9:
                reason='gap_over_240ms'
            elif any(pts[i+1]-pts[i]>config['maximum_native_step_seconds']+1e-9 for i in range(left,right)):
                reason='native_time_discontinuity'
            support_left=support_right=None
            if reason is None:
                support_left=next((i for i in range(left-1,-1,-1) if old.reliable(detections[i])),None)
                support_right=next((i for i in range(right+1,n-1) if old.reliable(detections[i])),None)
                if (support_left is None or support_right is None
                        or pts[left]-pts[support_left]>config['side_support_seconds']+1e-9
                        or pts[support_right]-pts[right]>config['side_support_seconds']+1e-9):
                    reason='missing_extra_side_support_within_80ms'
            crop=None
            if reason is None:
                reference={k:(detections[left][k]+detections[right][k])/2 for k in ('x','y')}
                crop=old.crop_for(reference,video['width'],video['height'])
                reliable_support={left,right,support_left,support_right}
                reliable_support.update(i for i in range(left-1,right+2) if old.reliable(detections[i]))
                if any(not old.inside(detections[i],crop) for i in reliable_support):
                    reason='reliable_support_outside_fixed_half_roi'
            if reason:
                exclusions.append(dict(video_id=vid,start_frame=start,end_frame=end,reason=reason));continue
            evidence=lambda frame:dict(frame=frame,pts_seconds=pts[frame],detection=dict(detections[frame]))
            sid=f'{vid}:gap:{left}:{right}'
            segment=dict(segment_id=sid,video_id=vid,camera_family=family[vid],width=video['width'],height=video['height'],
                left_frame=left,right_frame=right,weak_frames=list(range(start,end+1)),
                pts_seconds=pts[left:right+1],crop_xyxy=crop,
                anchors=dict(left=evidence(left),right=evidence(right)),
                side_support=dict(left=evidence(support_left),right=evidence(support_right)))
            segments.append(segment)
            for center in range(left,right+1):
                cases.append(dict(case_id=f'{vid}_{left:06d}_{right:06d}_{center:06d}_roi',
                    segment_id=sid,kind='roi_track',arms=['roi'],category='weak_segment',
                    video_id=vid,camera_family=family[vid],center_frame=center,frames=[center-1,center,center+1],crop_xyxy=crop))
    previous_plan_path=OLD/'runs/plan_v001/plan.json'
    previous_results_path=OLD/'runs/server_full_runtime_v001/collection_20261110T064933550689Z/extracted/runs/probe_v001/diagnostic/probe_results.jsonl'
    previous_plan=old.read(previous_plan_path)
    previous_results={r['case_id']:r for r in (json.loads(line) for line in previous_results_path.read_text(encoding='utf-8').splitlines())}
    if len(previous_plan['cases'])!=90 or len(previous_results)!=90:
        raise ValueError('Original fixed ninety control cases unavailable')
    for case in previous_plan['cases']:
        full=previous_results[case['case_id']]['arms']['full']
        cases.append(dict(case,kind='full_check',arms=['full'],
            previous_full_center=full['center'],previous_full_input_sha256=full['input_sha256'],
            previous_full_channels=full['channels']))
    selected={c['video_id'] for c in cases};metadata=[]
    for vid in sorted(selected):
        video=videos[vid];path=old.MEDIA_ROOT/video['path']
        if old.sha(path)!=video['media_sha256']:
            raise ValueError('Media identity mismatch: '+vid)
        metadata.append(dict(**{k:video[k] for k in ('clip_id','path','width','height','frame_count','pts_seconds','media_sha256')},
                             local_path=str(path),camera_family=family[vid]))
    if len({c['case_id'] for c in cases})!=len(cases):
        raise ValueError('Duplicate case identity')
    inputs=[Path(__file__),ASSOCIATION,OLD/'code/prepare_probe.py',old.SELECTOR,old.ALLOW,
        old.RESERVOIR/'runtime/videos.json',old.RESERVOIR/'runtime/observations.jsonl',
        old.RESERVOIR/'runtime/candidates.jsonl',old.RESERVOIR/'splits/lofo_by_video.json',
        old.CHANNELS,old.CHANNELS.with_name('window_channels.jsonl'),previous_plan_path,previous_results_path]
    counts=dict(development_videos=121,segments=len(segments),roi_videos=len({s['video_id'] for s in segments}),
        weak_frames=sum(len(s['weak_frames']) for s in segments),roi_forwards=len(cases)-90,full_check_forwards=90,
        total_forwards_with_one_warmup=len(cases)+1,decoded_video_frames=sum(v['frame_count'] for v in metadata),
        unique_rgb_frames=len({(c['video_id'],f) for c in cases for f in c['frames']}),
        source_segments=dict(Counter(s['camera_family'] for s in segments)),
        excluded_reasons=dict(Counter(e['reason'] for e in exclusions)))
    plan=dict(schema='roi_track_probe.v1',created_utc=datetime.now(timezone.utc).isoformat(),
        development_video_ids=sorted(allowed),input_root_local=str(old.MEDIA_ROOT),videos=metadata,segments=segments,cases=cases,
        config=config,counts=counts,scope=dict(labels_read=False,event_scores_read=False,new_training_runs=0,
            former33_used=False,external130_used=False,public15_used=False,model_forwards=0,media_decodes=0),
        trigger='Continuous CHANNEL-enriched weak run; original reliable endpoints and bounded extra side support',
        association='Unique complete single-component path with two-window agreement; no direction/acceleration penalty',
        full_checks='Original ninety cases, same full-input SHA and all channel coordinates/components required',
        input_sha256={old.relative(path):old.sha(path) for path in inputs})
    output.mkdir(parents=True)
    old.write(output/'plan.json',plan)
    old.write(output/'exclusions.json',exclusions)
    old.write(output/'run_status.json',dict(completed=True,exit_code=0,counts=counts,
        plan_sha256=old.sha(output/'plan.json'),wall_seconds=time.perf_counter()-started,**plan['scope']))
    print(json.dumps(dict(plan_path=str(output/'plan.json'),plan_sha256=old.sha(output/'plan.json'),counts=counts),ensure_ascii=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=EXP/'runs/plan_v001')
    args=parser.parse_args();prepare(args.output.resolve())
