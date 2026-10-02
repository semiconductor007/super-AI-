from pathlib import Path
import json, sys, hashlib, zipfile, datetime
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, '/participant/pingpang')
from participant.bounce_events import BounceConfig, detect_bounces, _segments, _remove_isolated, _slope
ROOT=Path('/mnt/storage/experiments/20261002_event_diagnosis')
RUN=Path('/mnt/storage/experiments/blurball_training_20260929/evaluation/best_trained/run_robust')
DATA=Path('/participant/pingpang/public_data')
cfg=BounceConfig()
manifest=json.loads((DATA/'manifest.json').read_text())
score=json.loads((RUN/'score.json').read_text())
gt=[dict(json.loads(line),_line=i+1) for i,line in enumerate((DATA/'gt_public.jsonl').read_text().splitlines())]
scores={v['video_id']:v for v in score['per_video']}
traces=[]
cached_reproduction=[]
for video in manifest['videos']:
    vid=video['video_id']
    raw=[json.loads(l) for l in (RUN/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
    trajectory=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence'],int(p['visible'])] for p in raw])
    events,diag=detect_bounces(trajectory,cfg)
    recorded=json.loads((RUN/'diagnostics'/f'{vid}_events.json').read_text())['events']
    cached_reproduction.append(dict(video_id=vid,equal=events==recorded))
    accepted=trajectory[np.isfinite(trajectory).all(1)&(trajectory[:,3]>=cfg.min_confidence)&(trajectory[:,4]>0)]
    filtered,removed=_remove_isolated(accepted,cfg)
    segments,filled=_segments(filtered,cfg)
    for event in gt:
        if event['video_id']!=vid or event['_line'] not in scores[vid]['fn_gt_lines']:
            continue
        f=event['frame_id']
        nearby=[]
        for p in raw:
            if abs(p['frame_id']-f)<=1 and p['visible']:
                d=float(np.hypot(p['x']-event['x'],p['y']-event['y']))
                if d<=50:
                    nearby.append(dict(frame_id=p['frame_id'],distance=d))
        details=[]
        for close in nearby:
            fid=close['frame_id']
            detail=dict(close)
            if fid in removed:
                detail['failure']=['isolated_outlier_removed']
            else:
                found=[(s,i) for s in segments for i,p in enumerate(s) if p[0]==fid]
                if not found:
                    detail['failure']=['not_accepted']
                else:
                    s,i=found[0];w=cfg.window
                    if i<w or i>=len(s)-w:
                        detail['failure']=['short_segment_support']
                    else:
                        before,after=s[i-w:i+1],s[i:i+w+1]
                        inc,out=_slope(before),_slope(after)
                        den=np.linalg.norm(inc)*np.linalg.norm(out)
                        turn=float(np.degrees(np.arccos(np.clip(np.dot(inc,out)/den,-1,1)))) if den>1e-8 else 0.
                        y=s[i,2];delta=out-inc
                        gates={
                            'original_support':before[:-1,5].sum()>0 and after[1:,5].sum()>0,
                            'local_y_max':y>=s[i-1,2] and y>=s[i+1,2],
                            'fall':y-before[0,2]>=cfg.min_fall,
                            'rise':y-after[-1,2]>=cfg.min_rise,
                            'incoming_down':inc[1]>=cfg.min_down_speed,
                            'outgoing_up':out[1]<=-cfg.min_up_speed,
                            'upward_impulse':-delta[1]>=cfg.min_y_velocity_change,
                            'turn':turn>=cfg.min_turn_degrees
                        }
                        detail.update(failure=[k for k,v in gates.items() if not v],
                                      incoming=inc.tolist(),outgoing=out.tolist(),delta=delta.tolist(),turn=turn,
                                      context=s[i-w:i+w+1,:4].tolist())
                        if not detail['failure']:
                            detail['failure']=['temporal_suppression_or_competing_match']
            details.append(detail)
        traces.append(dict(video_id=vid,angle=video['angle'],gt=event,
                           observable_within_scoring_tolerance=bool(nearby),
                           nearby=details,
                           raw_context=[p for p in raw if abs(p['frame_id']-f)<=3]))
summary=dict(fn_total=len(traces),
             observable=sum(t['observable_within_scoring_tolerance'] for t in traces),
             reproduction_all_equal=all(x['equal'] for x in cached_reproduction),
             reproduction=cached_reproduction)
byangle={}
for angle in sorted({t['angle'] for t in traces}):
    ts=[t for t in traces if t['angle']==angle]
    best=[min(t['nearby'],key=lambda d:(len(d['failure']),d['distance'])) for t in ts if t['nearby']]
    byangle[angle]=dict(fn=len(ts),observable=len(best),
        failure_counts=dict(Counter(k for d in best for k in d['failure'])))
report=dict(summary=summary,by_angle=byangle,traces=traces,
            scope='Trained robust checkpoint, public-set diagnostic; not an independent test or official leaderboard')
(ROOT/'analysis'/'trained_fn_diagnosis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps(dict(summary=summary,by_angle=byangle),ensure_ascii=False,indent=2))
for t in traces:
    if t['angle']=='0度':
        print(t['video_id'],t['gt']['frame_id'],
              [(d['frame_id'],d['failure'],[round(v,1) for v in d.get('incoming',[])],
                [round(v,1) for v in d.get('outgoing',[])]) for d in t['nearby']])

