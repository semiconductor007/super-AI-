"""Whole-reviewed-clip event scoring and interval supervision. Not official scoring.

An interval means ONE contact happened somewhere inside it, not every frame
is a contact. Overlapping bags jointly assign distinct frames. A three-class
head cannot encode two singleton contacts at the same frame: reject that case.
"""
import itertools
import math
import numpy as np


def components(events):
    """Connected interval components; touching inclusive boundaries overlap."""
    result=[]
    for e in sorted(events,key=lambda e:(e['a'],e['b'],e['kind'])):
        if e['kind'] not in (1,2) or e['a']<0 or e['b']<e['a']:
            raise ValueError('Invalid positive interval')
        if result and e['a']<=max(x['b'] for x in result[-1]):
            result[-1].append(e)
        else:result.append([e])
    return result


def assignments(group,max_combinations=100000):
    """Unique valid three-class sequences for a connected bag component."""
    a=min(e['a'] for e in group);b=max(e['b'] for e in group)
    if math.prod(e['b']-e['a']+1 for e in group)>max_combinations:
        raise ValueError('Interval component too large; do not silently approximate')
    sequences=set()
    for ids in itertools.product(*(range(e['a'],e['b']+1) for e in group)):
        if len(set(ids))!=len(ids):continue
        y=[0]*(b-a+1)
        for i,e in zip(ids,group):y[i-a]=e['kind']
        sequences.add(tuple(y))
    if not sequences:raise ValueError('Contacts cannot occupy distinct frames')
    return a,b,np.asarray(sorted(sequences),dtype=np.int64)


def bag_nll_numpy(probabilities,events):
    """Reference negative log likelihood; probability mass of valid sequences."""
    p=np.asarray(probabilities,dtype=np.float64)
    if p.ndim!=2 or p.shape[1]!=3 or not np.all(np.isfinite(p)):
        raise ValueError('Expected finite [frames,3] probabilities')
    if np.any(p<0) or not np.allclose(p.sum(axis=1),1):raise ValueError('Invalid probability rows')
    losses=[]
    for group in components(events):
        a,b,y=assignments(group)
        if b>=len(p):raise ValueError('Positive outside video')
        logp=np.log(np.maximum(p[a:b+1],np.finfo(np.float64).tiny))
        z=logp[np.arange(b-a+1)[None,:],y].sum(axis=1)
        top=z.max();losses.append(float(-top-np.log(np.exp(z-top).sum())))
    return losses


def bag_nll_torch(logits,events):
    """Same marginal objective with autograd. Torch imported only on server."""
    import torch
    logp=torch.log_softmax(logits,dim=-1);losses=[]
    for group in components(events):
        a,b,y=assignments(group)
        if b>=len(logits):raise ValueError('Positive outside video')
        target=torch.as_tensor(y,device=logits.device)
        rows=torch.arange(b-a+1,device=logits.device)[None,:]
        sequence=logp[a:b+1][rows,target].sum(dim=1)
        losses.append(-torch.logsumexp(sequence,dim=0))
    return torch.stack(losses) if losses else logits.sum().reshape(1)*0


def frame_set(intervals,n):
    ids=set()
    for a,b in intervals:
        if not 0<=a<=b<n:raise ValueError('Interval outside video')
        ids.update(range(a,b+1))
    return ids


def validate_coverage(row):
    """Scoring requires an explicitly reviewed, complete frame partition."""
    n=row['frames']
    positive=frame_set([(e['a'],e['b']) for e in row['events']],n)
    unknown=frame_set(row['unknown_intervals'],n)
    bg=frame_set(row['background_intervals'],n)
    if positive&unknown or positive&bg or unknown&bg:
        raise ValueError('Positive/background/unknown regions conflict')
    if positive|unknown|bg!=set(range(n)):raise ValueError('Unreviewed frames cannot count as background')
    if frame_set(row.get('inspected_ranges',[]),n)!=set(range(n)):
        raise ValueError('Full visual review provenance required')
    return unknown


def score(row,predictions,tolerance_frames=0):
    """Maximum same-class one-to-one interval match; duplicates/wrong class FP.

    Unmatched predictions in unknown regions are reported separately; ALL
    remaining unmatched predictions are false positives, including positives
    with the wrong type. Unknown regions cannot become true positives in the
    strict (zero-tolerance) score. No spatial accuracy is inferred here.
    """
    unknown=validate_coverage(row);n=row['frames']
    if not isinstance(tolerance_frames,int) or tolerance_frames<0:raise ValueError('Invalid tolerance')
    for p in predictions:
        if p['kind'] not in (1,2) or not isinstance(p['frame'],int) or not 0<=p['frame']<n:
            raise ValueError('Prediction outside video or invalid class')
    gt=row['events'];edges=[]
    for p in predictions:
        edges.append([j for j,e in enumerate(gt) if e['kind']==p['kind'] and
                      max(0,e['a']-tolerance_frames)<=p['frame']<=min(n-1,e['b']+tolerance_frames)])
    owner={}
    def augment(i,seen):
        for j in edges[i]:
            if j in seen:continue
            seen.add(j)
            if j not in owner or augment(owner[j],seen):owner[j]=i;return True
        return False
    for i in range(len(predictions)):augment(i,set())
    matched=set(owner.values());ignored={i for i,p in enumerate(predictions) if i not in matched and p['frame'] in unknown}
    fp=set(range(len(predictions)))-matched-ignored
    counts={}
    for kind in (1,2):
        tp=sum(gt[j]['kind']==kind for j in owner)
        false_positive=sum(predictions[i]['kind']==kind for i in fp)
        fn=sum(e['kind']==kind for e in gt)-tp
        denominator=2*tp+false_positive+fn
        counts[str(kind)]=dict(tp=tp,fp=false_positive,fn=fn,f1=2*tp/denominator if denominator else None)
    return dict(clip_id=row['clip_id'],classes=counts,
                matches=[dict(gt_index=j,prediction_index=i) for j,i in sorted(owner.items())],
                false_positive_indices=sorted(fp),ignored_unknown_indices=sorted(ignored),
                unknown_frames=len(unknown),total_frames=n,tolerance_frames=tolerance_frames)


def decode(probabilities,timestamps,thresholds=(.5,.5),radius_seconds=.04):
    """One winner per frame, same-class NMS only; no cross-class suppression."""
    p=np.asarray(probabilities);t=np.asarray(timestamps)
    if p.shape!=(len(t),3) or len(t)==0 or not np.all(np.isfinite(p)) or np.any(p<0) or not np.allclose(p.sum(axis=1),1):
        raise ValueError('Invalid dense probabilities')
    if not np.all(np.isfinite(t)) or np.any(np.diff(t)<=0):raise ValueError('Invalid PTS')
    if len(thresholds)!=2 or any(not 0<=v<=1 for v in thresholds) or radius_seconds<0:raise ValueError('Invalid decoder configuration')
    winner=p.argmax(axis=1);candidates=[]
    for i,k in enumerate(winner):
        if not k or p[i,k]<thresholds[k-1]:continue
        # A sustained plateau is one event candidate, not a new candidate every
        # suppression radius. Equal neighbors choose the first frame.
        if i and p[i-1,k]>=p[i,k]:continue
        if i+1<len(p) and p[i+1,k]>p[i,k]:continue
        candidates.append(dict(kind=int(k),frame=i,confidence=float(p[i,k])))
    accepted=[]
    for e in sorted(candidates,key=lambda e:(-e['confidence'],e['frame'])):
        if not any(a['kind']==e['kind'] and abs(t[a['frame']]-t[e['frame']])<=radius_seconds+1e-9 for a in accepted):
            accepted.append(e)
    return sorted(accepted,key=lambda e:e['frame'])
