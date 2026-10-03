"""CPU diagnostic, not the production A1 network or a competition submission.

Training uses annotated ball centers as an explicit oracle-input diagnostic.
Public evaluation uses frozen detector outputs; no public labels select weights.
"""
import argparse, hashlib, json, sys, time
from collections import Counter
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import numpy as np
from prepare_review import DATA, PACK, ROOT

EXP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'participant/pingpang'))
from participant.temporal_event_v1.features import make_windows

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
def now(): return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def prepare():
    labels=json.loads((EXP/'A_agent_labels.json').read_text(encoding='utf-8'))
    assert labels['batch_complete'] and len(labels['clips'])==25
    assert not set(labels['protected_clip_ids']) & {x['clip_id'] for x in labels['clips']}
    clips={x['clip_id']:x for x in DATA['clips']}
    plans=[]
    for row in labels['clips']:
        c=clips[row['clip_id']]; assert sha(PACK/c['video'])==row['video_sha256']
        n=len(c['frames']); assert n==row['decoded_frames']
        accepted=[];excluded=[]
        for e in row['events']:
            a,b=e['start_frame_id'],e['end_frame_id']; assert 0<=a<=b<n
            assert e['timestamp_start']==c['frames'][a]['timestamp'] and e['timestamp_end']==c['frames'][b]['timestamp']
            overlaps=lambda z:not(b<z['start_frame_id'] or a>z['end_frame_id'])
            reason=None
            if e['timestamp_end']-e['timestamp_start']>.15000001:reason='interval_over_150ms'
            elif any(overlaps(z) for z in row['uncertain_intervals']):reason='overlap_unknown'
            elif any(overlaps(z) for z in row['events'] if z['event_id']!=e['event_id']):reason='overlap_other_event'
            if reason:excluded.append(dict(event_id=e['event_id'],reason=reason))
            else:accepted.append(dict(event_id=e['event_id'],a=a,b=b,k=1 if e['event_type']=='bounce' else 2))
        negative=[]
        for z in row['flight_negative_intervals']:
            a,b=z['start_frame_id'],z['end_frame_id'];assert 0<=a<=b<n
            assert all(b<e['start_frame_id'] or a>e['end_frame_id'] for e in row['events']+row['uncertain_intervals'])
            negative.extend(range(a,b+1))
        # Group IDs are only a scene proxy, not verified independent matches.
        split='confirmation_proxy' if str(row['source_group']) in ('23','24') else 'development_proxy' if str(row['source_group']) in ('14','19') else 'train'
        plans.append(dict(clip_id=row['clip_id'],split=split,frames=n,events=accepted,excluded_events=excluded,negative_frames=negative))
    config=dict(created_at=now(),label_sha256=sha(EXP/'A_agent_labels.json'),
        input='ORACLE annotated xy for local training; frozen real detector xy for public diagnostic',
        production_ready=False, architecture='flattened 13x16 temporal features -> 32 tanh -> 3 logits',
        table_features='absent/masked for both training and evaluation',loss='exactly-one-event interval NLL + 0.5 mean flight background CE',
        epochs=180,seed=[20261003,20261004,20261005],learning_rate=.003,weight_decay=.0001,
        checkpoint='minimum development weak-label loss at epochs 10,20,...,180; ties earlier',
        threshold_grid=[.3,.4,.5,.6,.7,.8,.9],nms_seconds=.16,
        threshold_selection='max development annotated-region event micro F1; ties higher threshold',
        controls=['same initialization without training','same train intervals with shuffled contact types'],
        unknown_policy='no supervision, no negative label; conflicting positive intervals all excluded',
        confirmation='23/24 scene proxy held out from training and selection; labels remain agent weak',
        public='15 public videos previously used for baseline development; no threshold/weight tuning here',
        source_independence='UNVERIFIED; numeric groups and exact video hashes do not establish match separation',
        public_timing='nominal frame/fps; original decoded public PTS unavailable locally; training uses actual PTS',
        decisions_after_public='no further tuning in this pilot')
    out=EXP/'analysis/local_protocol.json'; assert not out.exists(),'Preserve frozen protocol'
    dump(out,dict(config=config,clips=plans,counts=dict(events_raw=sum(len(r['events']) for r in labels['clips']),events_accepted=sum(len(r['events']) for r in plans),excluded=Counter(e['reason'] for r in plans for e in r['excluded_events']),negative_frames=sum(len(r['negative_frames']) for r in plans))))
    print(json.dumps(json.loads(out.read_text(encoding='utf-8'))['counts']))

def feature(track,t,w,h):
    x,coordinates,known=make_windows(track,t,w,h)
    # No table supplied. These channels remain zero in both domains.
    return x.reshape(len(t),-1).astype(np.float64),coordinates,known

def examples(protocol):
    clips={x['clip_id']:x for x in DATA['clips']};out=[]
    for p in protocol['clips']:
        c=clips[p['clip_id']];t=np.array([f['timestamp'] for f in c['frames']])
        track=[dict(frame_id=i,visible=bool(f['ball_center']),x=f['ball_center'][0] if f['ball_center'] else None,y=f['ball_center'][1] if f['ball_center'] else None,confidence=1. if f['ball_center'] else 0.) for i,f in enumerate(c['frames'])]
        x,xy,known=feature(track,t,c['width'],c['height'])
        out.append(dict(p=p,x=x,t=t,xy=xy,known=known))
    return out

def forward(x,w):
    h=np.tanh(x@w[0]+w[1]); z=h@w[2]+w[3]
    lp=z-np.logaddexp.reduce(z,axis=1)[:,None]
    return h,lp

def loss_gradient(lp,rows):
    prob=np.exp(lp);grad=np.zeros_like(prob);loss=0.;cnt=0;offset=0
    for r in rows:
        for e in r['p']['events']:
            a,b,k=offset+e['a'],offset+e['b'],e['k'];part=lp[a:b+1]
            s=part[:,k]-part[:,0]+part[:,0].sum(); norm=np.logaddexp.reduce(s);q=np.exp(s-norm)
            g=prob[a:b+1].copy();g[:,k]-=q;g[:,0]-=1-q
            grad[a:b+1]+=g;loss-=norm;cnt+=1
        offset+=len(r['x'])
    if cnt:loss/=cnt;grad/=cnt
    ids=[];offset=0
    for r in rows:ids.extend(offset+i for i in r['p']['negative_frames']);offset+=len(r['x'])
    if ids:
        loss+=.5*float(-lp[ids,0].mean());g=prob[ids].copy();g[:,0]-=1;grad[ids]+=.5*g/len(ids)
    return float(loss),grad

def decode(lp,t,threshold):
    prob=np.exp(lp);k=1+prob[:,1:].argmax(axis=1);s=prob[np.arange(len(t)),k]
    candidates=np.flatnonzero(s>=threshold);accepted=[]
    for i in sorted(candidates,key=lambda i:(-s[i],i)):
        if all(abs(t[i]-t[j])>=.16-1e-8 for j,_ in accepted):accepted.append((int(i),int(k[i])))
    return sorted(accepted)

def weak_eval(rows,w,threshold):
    tp=fp=fn=0;per=[];class_correct=class_total=0;bg_correct=bg_total=0
    for r in rows:
        _,lp=forward(r['x'],w);pred=decode(lp,r['t'],threshold);p=r['p'];occupied=set(p['negative_frames']);matched=set();a_tp=a_fp=0
        for e in p['events']:
            occupied.update(range(e['a'],e['b']+1))
            # Interval classification diagnostic does not require an exact invented frame.
            votes=np.exp(lp[e['a']:e['b']+1,1:]).sum(axis=0)
            class_correct+=int(1+votes.argmax()==e['k']);class_total+=1
        for i,k in pred:
            if i not in occupied:continue # Cannot score unannotated frames as false positives.
            hit=next((j for j,e in enumerate(p['events']) if j not in matched and e['k']==k and e['a']<=i<=e['b']),None)
            if hit is None:a_fp+=1
            else:matched.add(hit);a_tp+=1
        a_fn=len(p['events'])-a_tp;tp+=a_tp;fp+=a_fp;fn+=a_fn
        ids=p['negative_frames'];bg_total+=len(ids);bg_correct+=int((np.exp(lp)[ids].argmax(axis=1)==0).sum()) if ids else 0
        per.append(dict(clip_id=p['clip_id'],tp=a_tp,fp=a_fp,fn=a_fn,ignored_predictions=sum(i not in occupied for i,k in pred)))
    return dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0.,interval_class_accuracy=class_correct/class_total if class_total else None,flight_frame_accuracy=bg_correct/bg_total if bg_total else None,events=class_total,flight_frames=bg_total,per_clip=per)

def train(protocol,rows,seed,sham=False):
    import copy
    train=copy.deepcopy([r for r in rows if r['p']['split']=='train']);dev=[r for r in rows if r['p']['split']=='development_proxy']
    rng=np.random.default_rng(seed);w=[rng.normal(0,.1,(208,32)),np.zeros(32),rng.normal(0,.1,(32,3)),np.array([1.,-1.,-1.])]
    initial=[a.copy() for a in w]
    if sham:
        ks=np.array([e['k'] for r in train for e in r['p']['events']]);rng.shuffle(ks);ix=0
        for r in train:
            for e in r['p']['events']:e['k']=int(ks[ix]);ix+=1
    # Fit preprocessing on training inputs only, never held-out or public frames.
    x=np.concatenate([r['x'] for r in train]);m=x.mean(axis=0);s=x.std(axis=0);s=np.maximum(s,.02)
    for r in rows:r['x']=(r['x']-m)/s
    for r in train:r['x']=(r['x']-m)/s
    x=np.concatenate([r['x'] for r in train]);xd=np.concatenate([r['x'] for r in dev])
    history=[];bestloss=float('inf');best=None;mom=[np.zeros_like(a) for a in w];var=[a.copy() for a in mom]
    start=time.perf_counter()
    for epoch in range(1,181):
        h,lp=forward(x,w);loss,g=loss_gradient(lp,train)
        dh=(g@w[2].T)*(1-h*h);gs=[x.T@dh,dh.sum(0),h.T@g,g.sum(0)]
        for j in range(4):
            gs[j]+= .0001*w[j] if j in (0,2) else 0
            mom[j]=.9*mom[j]+.1*gs[j];var[j]=.999*var[j]+.001*gs[j]**2
            w[j]-=.003*(mom[j]/(1-.9**epoch))/(np.sqrt(var[j]/(1-.999**epoch))+1e-8)
        if epoch%10==0:
            _,ld=forward(xd,w);devloss,_=loss_gradient(ld,dev);history.append(dict(epoch=epoch,train_loss=loss,development_loss=devloss))
            if devloss<bestloss:bestloss=devloss;best=[a.copy() for a in w];bestepoch=epoch
    threshold=max(protocol['config']['threshold_grid'],key=lambda z:(weak_eval(dev,best,z)['f1'],z))
    results=dict(seed=seed,shuffled_contact_types=sham,selected_epoch=bestepoch,threshold=threshold,history=history,elapsed_seconds=time.perf_counter()-start)
    for split in ('train','development_proxy','confirmation_proxy'):
        subset=[r for r in rows if r['p']['split']==split]
        results[split]=weak_eval(subset,best,threshold);results[split+'_untrained']=weak_eval(subset,initial,threshold)
    return best,m,s,results

def public_test(w,m,s,threshold,scorer_dir):
    sys.path.insert(0,str(scorer_dir));from score import load_events,score_events,prf
    data=ROOT/'participant/pingpang/public_data';videos=json.loads((data/'manifest.json').read_text(encoding='utf-8'))['videos'];by={v['video_id']:v for v in videos}
    gt=load_events(data/'gt_public.jsonl',by,ground_truth=True)
    old=ROOT/'experiments/20261002_sg_timefit/runs/full_lazy/outputs/pingpang';baseline=load_events(old/'predictions.jsonl',by)
    records=[];stats=[];oldstats=[];sources=[]
    for v in videos:
        vid=v['video_id'];p=old/'diagnostics'/f'{vid}_track.jsonl';track=[json.loads(z) for z in p.read_text(encoding='utf-8').splitlines()];assert len(track)==v['n_frames']
        t=np.arange(len(track))/v['fps'];x,xy,known=feature(track,t,v['width'],v['height']);_,lp=forward((x-m)/s,w)
        events=[dict(video_id=vid,frame_id=i,x=float(xy[i,0]),y=float(xy[i,1])) for i,k in decode(lp,t,threshold) if k==1 and known[i]]
        records.extend(events);stats.append(dict(video_id=vid,angle=v['angle'],**score_events(events,gt[vid])));oldstats.append(dict(video_id=vid,angle=v['angle'],**score_events(baseline[vid],gt[vid])));sources.append(dict(path=str(p.relative_to(ROOT)),sha256=sha(p)))
    def summary(rows):
        angles=[dict(angle=a,**prf(**{k:sum(r[k] for r in rows if r['angle']==a) for k in ('tp','fp','fn')})) for a in ('0度','45度','90度')]
        return dict(accuracy_out_of_75=sum(25*r['f1'] for r in angles),per_angle=angles,totals={k:sum(r[k] for r in rows) for k in ('tp','fp','fn')},per_video=rows)
    return dict(scope='Independent public GT, cached detector tracks; no full inference, no FPS, no production adoption',candidate=summary(stats),frozen_A0=summary(oldstats),sources=sources,gt_sha256=sha(data/'gt_public.jsonl')),records

def main():
    p=argparse.ArgumentParser();p.add_argument('--prepare',action='store_true');p.add_argument('--run');p.add_argument('--scorer-dir',type=Path);args=p.parse_args()
    if args.prepare:prepare();return
    protocol=json.loads((EXP/'analysis/local_protocol.json').read_text(encoding='utf-8'));assert protocol['config']['label_sha256']==sha(EXP/'A_agent_labels.json')
    out=EXP/'runs'/args.run;out.mkdir(parents=True,exist_ok=False);start=now();results=[]
    for seed in protocol['config']['seed']:
        for sham in (False,True):
            rows=examples(protocol);w,m,s,res=train(protocol,rows,seed,sham)
            name=f'{seed}_'+('shuffled' if sham else 'labelled');np.savez(out/(name+'.npz'),w0=w[0],w1=w[1],w2=w[2],w3=w[3],mean=m,std=s)
            res['checkpoint_sha256']=sha(out/(name+'.npz'))
            if not sham:
                pub,pred=public_test(w,m,s,res['threshold'],args.scorer_dir);res['public']=pub
                (out/(name+'_predictions.jsonl')).write_text(''.join(json.dumps(e)+'\n' for e in pred),encoding='utf-8',newline='\n')
            dump(out/(name+'_metrics.json'),res);results.append(res)
            print(json.dumps(dict(run=name,epoch=res['selected_epoch'],threshold=res['threshold'],heldout_f1=res['confirmation_proxy']['f1'],public_accuracy=res.get('public',{}).get('candidate',{}).get('accuracy_out_of_75')),ensure_ascii=False),flush=True)
    dump(out/'summary.json',dict(started_at=start,finished_at=now(),protocol_sha256=sha(EXP/'analysis/local_protocol.json'),results=results,training_runs=6,epochs_per_run=180,production_ready=False))
    dump(out/'run_status.json',dict(status='ok',exit_code=0,kind='local_cpu_oracle_input_diagnostic',training_runs=6,public_cached_replays=3,full_official_inference_runs=0,finished_at=now()))

if __name__=='__main__':main()
