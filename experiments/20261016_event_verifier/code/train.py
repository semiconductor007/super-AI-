"""Frozen conditional-contact pilot; confirmation data is not loaded in pilot."""
import argparse,copy,random,sys,time
from collections import Counter
from common import EXP,TASK,read,dump,sha,now,check_lock

def scores(model,samples,device):
    import numpy as np,torch
    from participant.event_verifier_v001.interval_loss import interval_nll,KINDS
    confusion=np.zeros((2,2),int);losses=[];predictions=[];coverage=Counter()
    model.eval()
    with torch.no_grad():
        for s in samples:
            logits=model(s['x'].to(device));p=torch.softmax(logits,-1).cpu().numpy()
            if s['groups']:losses.append(float(interval_nll(logits,s['groups'])))
            included={e['event_id'] for g in s['groups'] for e in g['events']}
            for e in s['events']:
                coverage['events_seen']+=1
                if e['event_id'] not in included:coverage['excluded_or_uncertain']+=1;continue
                frames=sorted(set(e['canonical_frames'])-set(s['unknown_frames']))
                prob=p[frames].mean(0);truth=KINDS[e['kind']];guess=int(prob.argmax());confusion[truth,guess]+=1
                predictions.append(dict(video_id=s['video_id'],segment_id=s['segment_id'],event_id=e['event_id'],truth=e['kind'],
                    predicted=['racket_hit','landing'][guess],landing_probability_given_contact=float(prob[1]),
                    interval_frames=frames,scope='Known contact interval conditional classification; not temporal spotting or official F1'))
    f1=[]
    for i in (0,1):
        tp=int(confusion[i,i]);den=int(confusion[i].sum()+confusion[:,i].sum());f1.append(2*tp/den if den else 0.)
    total=int(confusion.sum())
    return dict(mean_segment_nll=sum(losses)/len(losses) if losses else None,confusion=confusion.tolist(),
                classes=['racket_hit','landing'],accuracy=float(confusion.trace()/total) if total else None,
                conditional_macro_f1=sum(f1)/2,counts=dict(coverage),predictions=predictions)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--cache-run',required=True);ap.add_argument('--output',required=True)
    ap.add_argument('--seed',type=int,default=20261016);a=ap.parse_args();a.stage='pilot'
    target=EXP/'runs'/a.output;target.mkdir(parents=True,exist_ok=False);state=dict(status='running',started_at=now(),stage=a.stage,seed=a.seed)
    dump(target/'run_status.json',state)
    try:
        import numpy as np,torch
        sys.path.insert(0,str(TASK));from participant.event_verifier_v001.models import create
        from participant.event_verifier_v001.interval_loss import clusters,interval_nll
        torch.set_num_threads(2);torch.backends.mkldnn.enabled=False;torch.use_deterministic_algorithms(True)
        check_lock();protocol=read(EXP/'protocol.json');cfg=protocol['training'];split=read(EXP/'analysis/split.json')
        if a.seed not in cfg['seeds']:raise ValueError('Seed outside frozen protocol')
        cache=EXP/'runs'/a.cache_run;index=read(cache/'index.json')
        if index['protocol_sha256']!=sha(EXP/'protocol.json'):raise ValueError('Extraction protocol mismatch')
        if index['status']!='ok':raise ValueError('Incomplete extraction')
        # In pilot, not a single confirmation feature file is opened.
        roles=['train','development']
        samples={role:[] for role in roles};loaded=[]
        for r in index['segments']:
            role=next(role for role in ('train','development','confirmation') if r['video_id'] in split[role])
            if role not in samples:continue
            path=cache/r['path']
            if sha(path)!=r['sha256']:raise ValueError('Feature cache changed')
            with np.load(path,allow_pickle=False) as z:x=z['features'].copy()
            groups,excluded=clusters(r['events'],r['unknown_frames'])
            samples[role].append(dict(**r,x=torch.from_numpy(x),groups=groups,excluded=excluded));loaded.append(r['segment_id'])
        train=[s for s in samples['train'] if s['groups']];dev=samples['development']
        if not train or not any(s['groups'] for s in dev):raise ValueError('Both training and development supervision required')
        concat=torch.cat([s['x'] for s in train]);mean=concat.mean(0);std=concat.std(0).clamp_min(.1)
        for role in samples:
            for s in samples[role]:s['x']=(s['x']-mean)/std
        dump(target/'data_identity.json',dict(protocol_sha256=sha(EXP/'protocol.json'),cache_index_sha256=sha(cache/'index.json'),
            source_lock_sha256=sha(EXP/'analysis/source_lock.json'),loaded_segments=loaded,confirmation_features_loaded=0,
            normalization_fit='training only',mean=mean.tolist(),std=std.tolist(),supervision='known-contact conditional class; no background'))
        from participant.event_verifier_v001.interval_loss import KINDS
        train_counts=Counter(e['kind'] for s in train for g in s['groups'] for e in g['events'])
        majority=max(('racket_hit','landing'),key=lambda kind:(train_counts[kind],-KINDS[kind]))
        dev_counts=Counter(e['kind'] for s in dev for g in s['groups'] for e in g['events'])
        majority_accuracy=dev_counts[majority]/sum(dev_counts.values())
        majority_f1=dev_counts[majority]/(sum(dev_counts.values())+dev_counts[majority])
        controls=dict(majority_class_from_training=majority,train_counts=dict(train_counts),development_counts=dict(dev_counts),
                      development_accuracy=majority_accuracy,development_conditional_macro_f1=majority_f1)
        dump(target/'majority_control.json',controls)
        result={};device=torch.device('cpu')
        for arm in ('linear','temporal'):
            random.seed(a.seed);np.random.seed(a.seed);torch.manual_seed(a.seed);rng=random.Random(a.seed)
            model=create(arm,concat.shape[1]).to(device);opt=torch.optim.AdamW(model.parameters(),lr=cfg[arm+'_lr'],weight_decay=cfg['weight_decay'])
            best=None;best_nll=float('inf');history=[];steps=0;t0=time.perf_counter()
            for epoch in range(1,cfg['epochs']+1):
                model.train();order=list(train);rng.shuffle(order);losses=[]
                for s in order:
                    opt.zero_grad(set_to_none=True);loss=interval_nll(model(s['x'].to(device)),s['groups'])
                    if not torch.isfinite(loss):raise RuntimeError('Non-finite loss')
                    loss.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),cfg['gradient_clip'],error_if_nonfinite=True)
                    opt.step();steps+=1;losses.append(float(loss.detach()))
                metrics=scores(model,dev,device);nll=metrics['mean_segment_nll']
                history.append(dict(epoch=epoch,training_nll=sum(losses)/len(losses),development_nll=nll,development_conditional_macro_f1=metrics['conditional_macro_f1']))
                if nll<best_nll:best_nll=nll;best=dict(epoch=epoch,state=copy.deepcopy(model.state_dict()))
                if epoch%10==0:dump(target/(arm+'_history.json'),history);print(arm,epoch,round(nll,5),flush=True)
            model.load_state_dict(best['state']);metrics=scores(model,dev,device)
            ck=target/(arm+'_best.pth');torch.save(dict(model_state_dict=best['state'],model=arm,features=concat.shape[1],mean=mean,std=std,
                epoch=best['epoch'],seed=a.seed,protocol_sha256=sha(EXP/'protocol.json'),scope='conditional contact classification pilot, not accepted production'),ck)
            result[arm]=dict(best_epoch=best['epoch'],steps=steps,parameters=sum(p.numel() for p in model.parameters()),
                elapsed_sec=time.perf_counter()-t0,checkpoint_sha256=sha(ck),development=metrics)
            dump(target/(arm+'_history.json'),history);dump(target/(arm+'_metrics.json'),result[arm])
        dump(target/'comparison.json',dict(scope='Development pilot, no official score or full inference FPS, no confirmation evaluation',arms=result,majority_control=controls))
        state.update(status='pilot_completed',exit_code=0,finished_at=now(),confirmation_evaluated=False)
    except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:dump(target/'run_status.json',state);(target/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
