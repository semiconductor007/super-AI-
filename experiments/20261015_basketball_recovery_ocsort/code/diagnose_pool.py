"""Check the previous 1989 observations against C1's actual pre-low-association Lost pool."""
import collections, json, pathlib
import numpy as np

def run_diagnosis(output,previous_run,cache_path):
    from participant.bb_bytetrack_v1.matching import ious
    cache={(r['video_id'],r['frame_id']):r['detections'] for r in
        map(json.loads,cache_path.read_text(encoding='utf-8').splitlines())}
    trace={(r['video_id'],r['frame_id']):r for r in
        map(json.loads,(output/'D_C1/trace.jsonl').read_text(encoding='utf-8').splitlines())}
    counts=collections.Counter(); examples=[]; pervideo=collections.defaultdict(collections.Counter)
    events=[json.loads(s) for s in (previous_run/'newly_missed.jsonl').read_text(encoding='utf-8').splitlines()]
    for e in events:
        if e['category']!='eligible_cached_box_not_emitted_as_eligible_raw_box': continue
        best=max(e['eligible_cached_candidates'],key=lambda x:x['iou'])
        if not(best['status']=='unmatched' and best['score']<.6): continue
        counts['previous_low_unmatched_events']+=1
        key=(e['video_id'],e['frame_id']); t=trace[key]; dets=cache[key]; idx=best['index']
        lost=[p for p in t['low_pool'] if p['state']==2]
        short=[p for p in lost if 1<=p['gap']<=3]
        overlap=ious([p['pred_bbox'] for p in short],[dets[idx][:4]]).ravel()
        near=[p for p,x in zip(short,overlap) if x>=.5]
        if near:
            unused=[d['index'] for d in t['detections'] if d['status']=='unmatched' and .1<d['score']<.6]
            matrix=ious([p['pred_bbox'] for p in short],[dets[i][:4] for i in unused])>=.5
            j=unused.index(idx)
            unique=any(matrix[r,j] and matrix[r].sum()==1 and matrix[:,j].sum()==1 for r in range(len(short)))
            bucket='short_lost_spatially_eligible_unique' if unique else 'short_lost_spatially_eligible_but_ambiguous'
        elif short: bucket='short_lost_exists_but_no_spatially_eligible_match'
        elif lost: bucket='only_longer_lost_tracks'
        else: bucket='no_unmatched_lost_track'
        counts[bucket]+=1; pervideo[e['video_id']][bucket]+=1
        if sum(x['bucket']==bucket for x in examples)<2:
            examples.append({'bucket':bucket,'video_id':key[0],'frame_id':key[1],
                'gt_track_id':e['gt_track_id'],'detection_index':idx,'bbox':dets[idx][:4],
                'eligible_lost':near,'score':best['score']})
    assert counts['previous_low_unmatched_events']==1989,counts
    report={'scope':'Prior B0-hit/C1-missed events with best eligible score<.6 and unmatched; no oracle outcome assumption',
        'counts':dict(counts),'per_video':{k:dict(v) for k,v in pervideo.items()},'examples':examples,
        'note':'Eligibility is a mechanism check, not proof of same physical identity; A rollout may diverge after earlier recoveries'}
    (output/'low_pool_diagnosis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report['counts'],ensure_ascii=False),flush=True)
    return report
