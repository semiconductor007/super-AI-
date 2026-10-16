"""Marginal conditional class likelihood over compatible interval assignments.

No background class or negative supervision outside annotated contacts.
Overlapping events occupy distinct latent frames; their order is unknown
unless disjoint original intervals prove it. Do not break ties by class/ID.
"""
import itertools,math
import torch

KINDS={'racket_hit':0,'landing':1}

def clusters(events,unknown_frames=()):
    unknown=set(unknown_frames);usable=[];excluded=[]
    for e in events:
        if not e['label_eligible'] or not e['canonical_frames']:
            excluded.append(dict(event_id=e['event_id'],reason='ineligible_or_unsampled'));continue
        frames=sorted(set(e['canonical_frames'])-unknown)
        if not frames:
            excluded.append(dict(event_id=e['event_id'],reason='uncertain_interval_overlap'));continue
        usable.append(dict(event_id=e['event_id'],kind=e['kind'],frames=frames,native_interval=e['native_interval']))
    usable.sort(key=lambda e:(min(e['frames']),max(e['frames']),e['event_id']))
    groups=[]
    for e in usable:
        if not groups or min(e['frames'])>max(max(r['frames']) for r in groups[-1]):groups.append([])
        groups[-1].append(e)
    output=[]
    for group in groups:
        combinations=math.prod(len(e['frames']) for e in group)
        if combinations>200000:raise ValueError('Interval assignment search too large; inspect labels')
        def compatible(path):
            if len(set(path))!=len(path):return False
            return all(not (a['native_interval'][1]<b['native_interval'][0]) or path[i]<path[j]
                       for i,a in enumerate(group) for j,b in enumerate(group) if i!=j)
        paths=[p for p in itertools.product(*(e['frames'] for e in group)) if compatible(p)]
        if not paths:
            excluded.extend(dict(event_id=e['event_id'],reason='no_distinct_ordered_sampling_assignment') for e in group);continue
        output.append(dict(events=group,paths=[list(p) for p in paths]))
    return output,excluded

def interval_nll(logits,groups):
    if not groups:raise ValueError('No supervised event bags')
    logp=torch.log_softmax(logits,dim=-1);parts=[];count=0
    for group in groups:
        classes=torch.tensor([KINDS[e['kind']] for e in group['events']],device=logits.device)
        paths=torch.tensor(group['paths'],device=logits.device)
        if paths.min()<0 or paths.max()>=len(logits):raise ValueError('Bag outside logits')
        scores=logp[paths,classes[None]].sum(dim=1)
        parts.append(-(torch.logsumexp(scores,0)-math.log(len(scores))))
        count+=len(group['events'])
    return torch.stack(parts).sum()/count
