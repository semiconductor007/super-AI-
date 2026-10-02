"""Reject incomplete or misaligned event labels before training data creation."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def validate(document, inventory, inventory_sha256, require_complete=True):
    if document.get('schema_version')!=1 or document.get('inventory_sha256')!=inventory_sha256:
        raise ValueError('Label schema or dataset fingerprint mismatch')
    if not str(document.get('reviewer','')).strip():
        raise ValueError('Reviewer identity is required')
    rows={c['clip_id']:c for c in inventory['clips']}
    seen=set(); reviewed=events=uncertain=0
    for clip in document.get('clips',[]):
        cid=clip['clip_id']
        if cid not in rows or cid in seen:raise ValueError('Unknown/duplicate clip')
        seen.add(cid);meta=rows[cid]
        if clip.get('video_sha256')!=meta['video_sha256']:raise ValueError('Video fingerprint mismatch')
        complete=clip.get('full_video_reviewed') is True and clip.get('review_status')=='primary_review_complete'
        if require_complete and not complete:raise ValueError('Incomplete review cannot supply negative labels: '+cid)
        reviewed+=int(complete);used=set()
        uncertain_intervals=[]
        for event in clip.get('events',[]):
            fid=event.get('frame_id');kind=event.get('event_type')
            if not isinstance(fid,int) or isinstance(fid,bool) or not 0<=fid<meta['decoded_frames'] or fid in used:
                raise ValueError('Invalid/duplicate original event frame')
            used.add(fid)
            if kind not in ['bounce','racket','uncertain']:raise ValueError('Unknown event type')
            ts=event.get('timestamp')
            if not isinstance(ts,(float,int)) or not math.isfinite(ts) or abs(ts-meta['timestamps_seconds'][fid])>1e-6:
                raise ValueError('Event timestamp not aligned with original decoded PTS')
            end=event.get('end_frame_id',fid)
            if not isinstance(end,int) or isinstance(end,bool) or not fid<=end<meta['decoded_frames'] or (kind!='uncertain' and end!=fid):
                raise ValueError('Invalid event interval')
            if complete and event.get('review_status')!='primary_review_complete':raise ValueError('Event review status mismatch')
            if kind=='bounce':
                for key,limit in [('x',meta['width']),('y',meta['height'])]:
                    value=event.get(key)
                    if not isinstance(value,(int,float)) or not math.isfinite(value) or not 0<=value<limit:
                        raise ValueError('Bounce coordinate missing/out of bounds')
            if kind=='uncertain':uncertain+=1;uncertain_intervals.append((fid,end))
            else:events+=1
        if any(a<=e['frame_id']<=b for a,b in uncertain_intervals for e in clip.get('events',[]) if e['event_type']!='uncertain'):
            raise ValueError('Known event conflicts with uncertain interval')
    if not seen:raise ValueError('No labeled clips')
    return dict(clips=len(seen),primary_reviewed_clips=reviewed,known_events=events,uncertain_intervals=uncertain,
                ready_for_training=False,remaining_gate='Source split freeze and annotation adjudication; primary review alone is insufficient')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('labels',type=Path);p.add_argument('inventory',type=Path);p.add_argument('--allow-drafts',action='store_true');args=p.parse_args()
    raw=args.inventory.read_bytes()
    print(json.dumps(validate(json.loads(args.labels.read_text()),json.loads(raw),hashlib.sha256(raw).hexdigest(),not args.allow_drafts),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
