"""Score every prediction on reviewed video; UNKNOWN is explicit, never silently omitted."""
import numpy as np

def validate(row):
    n=row['decoded_frames']; coverage=np.zeros(n,dtype=np.int8)
    for kind,key in enumerate(('verified_background_intervals','events','uncertain_intervals'),1):
        for e in row[key]:
            a,b=e['start_frame_id'],e['end_frame_id'];assert 0<=a<=b<n
            assert not coverage[a:b+1].any(), 'Overlap'
            coverage[a:b+1]=kind
    assert coverage.all(), 'Coverage incomplete'
    return coverage

def evaluate(row,predictions):
    coverage=validate(row); events=row['events']; unknown=[]; valid=[]
    for index,(frame,kind) in enumerate(predictions):
        assert 0<=frame<len(coverage) and kind in (1,2)
        (unknown if coverage[frame]==3 else valid).append(index)
    links={i:[j for j,e in enumerate(events)
        if {'bounce':1,'racket':2}[e['event_type']]==predictions[i][1]
        and e['start_frame_id']<=predictions[i][0]<=e['end_frame_id']] for i in valid}
    # Maximum bipartite matching; duplicates and wrong-type predictions are FP.
    match={}
    def visit(i,seen):
        for j in links[i]:
            if j in seen:continue
            seen.add(j)
            if j not in match or visit(match[j],seen):match[j]=i;return True
        return False
    for i in valid:visit(i,set())
    matched=set(match.values());tp=len(match);fp=len(valid)-tp;fn=len(events)-tp
    return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,
        unknown_predictions=len(unknown),predictions=len(predictions),
        unknown_frames=int((coverage==3).sum()),frames=len(coverage),
        ledger=[dict(frame_id=int(i),event_type='bounce' if k==1 else 'racket',
            result='UNKNOWN' if j in unknown else 'TP' if j in matched else 'FP')
            for j,(i,k) in enumerate(predictions)],
        scope='coarse interval matching against agent review, not official frame/coordinate score')

def decode(prob,t,threshold,require_background_competition=True):
    """Same-category peak suppression only; different contacts may be adjacent."""
    candidates=[]
    for k in (1,2):
        s=prob[:,k]
        for i in range(len(t)):
            if s[i]<threshold:continue
            if require_background_competition and s[i]<=prob[i,0]:continue
            if i and s[i-1]>=s[i]:continue
            if i+1<len(t) and s[i+1]>s[i]:continue
            candidates.append((i,k,float(s[i])))
    # Only suppress equal-class peaks within 40ms, one original sampling period.
    accepted=[]
    for i,k,s in sorted(candidates,key=lambda e:(-e[2],e[0])):
        if all(k!=prior or abs(t[i]-t[j])>=.04-1e-8 for j,prior in accepted):accepted.append((i,k))
    return sorted(accepted)

def checks():
    def row():return dict(decoded_frames=10,events=[dict(event_type='bounce',start_frame_id=2,end_frame_id=2),
        dict(event_type='racket',start_frame_id=3,end_frame_id=3)],
        uncertain_intervals=[dict(start_frame_id=8,end_frame_id=9)],verified_background_intervals=[
        dict(start_frame_id=0,end_frame_id=1),dict(start_frame_id=4,end_frame_id=7)])
    r=evaluate(row(),[(2,1),(3,2),(6,1),(9,1),(2,1)])
    assert (r['tp'],r['fp'],r['fn'],r['unknown_predictions'])==(2,2,0,1)
    assert len(r['ledger'])==5
    prob=np.tile([.9,.05,.05],(10,1));prob[2]=[.1,.8,.1];prob[3]=[.1,.1,.8]
    assert decode(prob,np.arange(10)/60,.2)==[(2,1),(3,2)]
    assert not decode(np.tile([.7,.2,.1],(10,1)),np.arange(10)/60,.15)
    invalid=row();invalid['verified_background_intervals'].pop()
    try:validate(invalid)
    except AssertionError:pass
    else:raise AssertionError('Missing coverage was accepted')
    print('Evaluation checks passed: background FP, duplicate, UNKNOWN ledger, adjacent classes, background competition, incomplete coverage')

if __name__=='__main__':checks()
