"""Pose veto and score-order NMS; skip candidates already suppressed by output."""


def lazy_nms(candidates,infer_batch,classify,batch_size=4,min_gap=6):
    ordered=sorted(candidates,key=lambda p:(-p['score'],p['frame_id']))
    accepted=[];cursor=0;queried=[];rejected=0;suppressed=0;batches=0;evidence=[]
    def overlap(c):return any(abs(c['frame_id']-e['frame_id'])<min_gap for e in accepted)
    while cursor<len(ordered):
        batch=[]
        while cursor<len(ordered) and len(batch)<batch_size:
            c=ordered[cursor];cursor+=1
            if overlap(c):suppressed+=1
            else:batch.append(c)
        if not batch:continue
        poses=infer_batch(batch);batches+=1;queried.extend(c['frame_id'] for c in batch)
        for c in batch:
            # Earlier members of this batch may now suppress this candidate.
            if overlap(c):suppressed+=1;continue
            keep,detail=classify(c,poses);evidence.append(detail)
            if keep:accepted.append(c)
            else:rejected+=1
    accepted.sort(key=lambda e:e['frame_id'])
    return accepted,dict(candidates=len(candidates),pose_frames=len(queried),avoided_pose_frames=len(candidates)-len(queried),
                         pose_batches=batches,rejected_near_wrist=rejected,suppressed_candidates=suppressed,
                         queried_frame_ids=queried,evidence=evidence)
