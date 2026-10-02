"""Generate human-review windows from supplied ball boxes, never event truth."""
import argparse
import json
from pathlib import Path
import numpy as np

CONFIG=dict(context_seconds=.12,min_side_observations=2,minimum_speed=.12,
            minimum_impulse=.10,impulse_quantile=.65,peak_radius=2,review_radius=3)


def propose(frames,width,height):
    times=np.array([f['timestamp'] for f in frames],float)
    if len(times)<3 or not np.all(np.diff(times)>0):return []
    xy=np.array([f['ball_center'] if f.get('ball_center') is not None else [np.nan,np.nan]
                 for f in frames],float)/[width,height]
    visible=np.isfinite(xy).all(1);scores=np.zeros(len(frames));gap_edges=set()
    for i in range(len(frames)):
        if visible[i] and ((i>0 and not visible[i-1]) or (i+1<len(frames) and not visible[i+1])):
            gap_edges.add(i)
        if not visible[i]:continue
        sides=[]
        for side in [-1,1]:
            idx=np.flatnonzero(visible & (side*(times-times[i])>=0) &
                               (side*(times-times[i])<=CONFIG['context_seconds']+1e-8))
            if len(idx)<CONFIG['min_side_observations']:break
            local=times[idx]-times[i]
            velocity=np.linalg.lstsq(np.column_stack([local,np.ones(len(idx))]),xy[idx],rcond=None)[0][0]
            sides.append(velocity)
        if len(sides)==2 and max(np.linalg.norm(v) for v in sides)>=CONFIG['minimum_speed']:
            scores[i]=np.linalg.norm(sides[1]-sides[0])
    moving=scores[scores>0]
    threshold=max(CONFIG['minimum_impulse'],float(np.quantile(moving,CONFIG['impulse_quantile']))) if len(moving) else float('inf')
    peaks=[]
    for i,score in enumerate(scores):
        lo=max(0,i-CONFIG['peak_radius']);hi=min(len(frames),i+CONFIG['peak_radius']+1)
        if score>=threshold and i==lo+int(np.argmax(scores[lo:hi])):peaks.append((i,'motion_change',float(score)))
    peaks.extend((i,'ball_box_gap',None) for i in sorted(gap_edges))
    windows=[]
    for i,reason,score in sorted(peaks):
        start=max(0,i-CONFIG['review_radius']);end=min(len(frames)-1,i+CONFIG['review_radius'])
        item=dict(start_frame_id=start,end_frame_id=end,anchor_frame_id=i,
                  start_timestamp=float(times[start]),end_timestamp=float(times[end]),
                  reasons=[reason],impulse_score=score,review_status='proposal_only')
        if windows and start<=windows[-1]['end_frame_id']:
            previous=windows[-1];previous['end_frame_id']=max(previous['end_frame_id'],end)
            previous['end_timestamp']=float(times[previous['end_frame_id']])
            previous['reasons']=sorted(set(previous['reasons']+[reason]))
        else:windows.append(item)
    return windows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package',type=Path);parser.add_argument('output',type=Path)
    parser.add_argument('--diagnostic-labels',type=Path);args=parser.parse_args()
    if args.output.exists():raise FileExistsError('Preserve earlier proposal output')
    data=json.loads((args.package/'data.js').read_text(encoding='utf-8').split(' = ',1)[1].strip().rstrip(';'))
    rows=[]
    for c in data['clips']:
        windows=propose(c['frames'],c['width'],c['height'])
        rows.append(dict(clip_id=c['clip_id'],total_frames=len(c['frames']),windows=windows,
                         review_window_frames=sum(w['end_frame_id']-w['start_frame_id']+1 for w in windows)))
    result=dict(package_id=data['package_id'],inventory_sha256=data['inventory_sha256'],
                source='Official ball annotation centers, not runtime detector predictions',config=CONFIG,
                generates_training_labels=False,full_video_review_still_required=True,clips=rows)
    if args.diagnostic_labels:
        labels=json.loads(args.diagnostic_labels.read_text(encoding='utf-8'));diagnostics=[]
        for c in labels['clips']:
            if not c.get('full_video_reviewed'):continue
            windows=next(row['windows'] for row in rows if row['clip_id']==c['clip_id'])
            events=[e for e in c['events'] if e['event_type']!='uncertain']
            missing=[e['frame_id'] for e in events if not any(w['start_frame_id']<=e['frame_id']<=w['end_frame_id'] for w in windows)]
            diagnostics.append(dict(clip_id=c['clip_id'],primary_events=len(events),covered=len(events)-len(missing),missing_frames=missing,
                                    interpretation='Same pilot primary labels; review-window coverage only, not event accuracy, time saved or independent validation'))
        result['pilot_diagnostics']=diagnostics
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(dict(clips=[{k:c[k] for k in ['clip_id','total_frames','review_window_frames']} for c in rows],diagnostics=result.get('pilot_diagnostics')),indent=2))


if __name__=='__main__':main()
