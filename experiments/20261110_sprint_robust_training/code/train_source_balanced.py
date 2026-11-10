"""Fixed source-balanced risk; unchanged CHANNEL models, visits and inference."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(ROOT / 'experiments/20261108_channel_event_adaptation/code'))
import train_adapted as base


def weights_for_sources(sources):
    count = Counter(sources)
    return np.asarray([len(sources) / (len(count) * count[s]) for s in sources], dtype=np.float32)


def background_mean(logp, positions, weights):
    import torch
    losses = [(-logp[p, 2] * logp.new_tensor(w)).mean() for p, w in zip(positions, weights) if p]
    return torch.stack(losses).mean() if losses else logp.sum() * 0


def dense_batch(model, x, z, windows, groups, bg, old_loss, event_weights, bg_weights):
    import torch
    variants = [(owner,v) for owner,g in enumerate(groups) for v in g['variants']]
    centers = sorted({i for _,v in variants for i in v['indices']} | {i for rows in bg.values() for i in rows})
    active = sorted({i for c in centers for i in windows[c]['member_rows']})
    local, center_local = {i:j for j,i in enumerate(active)}, {i:j for j,i in enumerate(centers)}
    embeddings = model.encode(x[active], z[active])
    logits = model.candidate_logits(embeddings, [[local[i] for i in windows[c]['member_rows']] for c in centers], [local[c] for c in centers])
    mil, other = old_loss.event_loss_terms(logits, [[center_local[i] for i in v['indices']] for _,v in variants], [v['class_id'] for _,v in variants])
    per_event = base.mean_by_owner(mil+other, [owner for owner,_ in variants], len(groups))
    event = (per_event * per_event.new_tensor(event_weights)).mean()
    logp = torch.log_softmax(logits,-1)
    background = background_mean(logp, [[center_local[i] for i in bg[view]] for view in base.VIEWS], [bg_weights[view] for view in base.VIEWS])
    return .5*(event+background),event,background,len(active)


def window_batch(model, x, z, windows, supervision, groups, bg, event_weights, bg_weights):
    import torch
    variants = [(owner,v) for owner,g in enumerate(groups) for v in g['variants']]
    positives = [(vi,supervision['positive_windows'][pi]) for vi,(_,v) in enumerate(variants) for pi in v['positive_window_indices']]
    negative = [(view,wi) for view in base.VIEWS for wi in bg[view]]
    window_ids = [p['window_index'] for _,p in positives]+[wi for _,wi in negative]
    active = sorted({i for wi in window_ids for i in windows[wi]['member_rows']})
    local = {i:j for j,i in enumerate(active)}
    members = [[local[i] for i in windows[wi]['member_rows']] for wi in window_ids]
    embeddings = model.encode(x[active],z[active])
    logp = torch.log_softmax(model.window_logits(embeddings,members),-1)
    location = model.location(embeddings)
    n,width=len(positives),max(len(m) for m in members[:len(positives)])
    padded=np.zeros((n,width),dtype=np.int64)
    valid,targets=np.zeros((n,width),dtype=bool),np.zeros((n,width),dtype=bool)
    for j,(_,p) in enumerate(positives):
        size=len(members[j]); padded[j,:size],valid[j,:size]=members[j],True
        target_rows=set(p['positive_rows'])
        targets[j,:size]=[i in target_rows for i in windows[p['window_index']]['member_rows']]
    assert targets.any(axis=1).all()
    kinds=torch.tensor([p['class_id'] for _,p in positives],dtype=torch.long)
    gathered=location[torch.from_numpy(padded)].gather(2,kinds[:,None,None].expand(-1,width,1)).squeeze(-1)
    nll=torch.logsumexp(gathered.masked_fill(~torch.from_numpy(valid),-torch.inf),1)-torch.logsumexp(gathered.masked_fill(~torch.from_numpy(targets),-torch.inf),1)
    by_variant=base.mean_by_owner(-logp[torch.arange(n),kinds]+nll,[vi for vi,_ in positives],len(variants))
    per_event=base.mean_by_owner(by_variant,[owner for owner,_ in variants],len(groups))
    event=(per_event*per_event.new_tensor(event_weights)).mean()
    background=background_mean(logp,[[n+j for j,(v,_) in enumerate(negative) if v==view] for view in base.VIEWS], [bg_weights[view] for view in base.VIEWS])
    return .5*(event+background),event,background,len(active)


def fold_weights(kind,index,windows,groups,bg):
    family={r['video_id']:r['camera_family'] for r in index}
    event_sources=[family[g['video_id']] for g in groups]
    bg_source={view:[index[i]['camera_family'] if kind=='dense' else family[windows[i]['video_id']] for i in bg[view]] for view in base.VIEWS}
    ew=weights_for_sources(event_sources)
    bw={v:dict(zip(bg[v],weights_for_sources(bg_source[v]).tolist())) for v in base.VIEWS}
    receipt=dict(event_counts=dict(Counter(event_sources)),background_counts={v:dict(Counter(bg_source[v])) for v in base.VIEWS},event_weight_range=[float(ew.min()),float(ew.max())],weighted_event_mean=float(ew.mean()))
    assert abs(float(ew.mean())-1)<1e-6
    return ew,bw,receipt


def check_reductions(data,kind,runtime):
    import torch
    _,_,index,windows,supervision,folds,sequence,summary=data
    models,normmod,featuremod,old_loss=runtime
    groups,bg,_=base.membership(kind,index,windows,supervision,folds[0])
    selected=groups[:3]; negatives={v:bg[v][:4] for v in base.VIEWS}
    norm=base.read(base.old_normalization(kind,folds[0])[0])
    x=torch.from_numpy(normmod.transform(sequence,norm['sequence'],'tcn'))
    z=torch.from_numpy(featuremod.transform(summary,norm['summary']))
    torch.manual_seed(base.TRAINING['seed']); model=models[kind]().eval()
    ones={v:[1.]*len(negatives[v]) for v in base.VIEWS}
    with torch.inference_mode():
        if kind=='dense':
            a=base.dense_batch(model,x,z,windows,selected,negatives,old_loss)
            b=dense_batch(model,x,z,windows,selected,negatives,old_loss,np.ones(3),ones)
        else:
            a=base.window_batch(model,x,z,windows,supervision,selected,negatives)
            b=window_batch(model,x,z,windows,supervision,selected,negatives,np.ones(3),ones)
    assert all(torch.equal(a[i],b[i]) for i in range(3))
    test_sources=['a','a','a','b']; w=weights_for_sources(test_sources)
    assert np.isclose(np.dot(w,[1,2,3,10])/4,6)
    return dict(kind=kind,unit_weights_exactly_equal_original=True,equal_source_risk_handcheck=True,loss=float(a[0]))


def fit(data,kind,fold,out,runtime,resume_from=None):
    import torch
    _,_,index,windows,supervision,_,sequence,summary=data
    models,normmod,featuremod,old_loss=runtime
    out.mkdir(parents=True,exist_ok=False)
    groups,bg,legal=base.membership(kind,index,windows,supervision,fold)
    event_weights,bg_weights,weight_receipt=fold_weights(kind,index,windows,groups,bg)
    norm_path,old_membership=base.old_normalization(kind,fold)
    norm=base.read(norm_path)
    x=torch.from_numpy(normmod.transform(sequence,norm['sequence'],'tcn'))
    z=torch.from_numpy(featuremod.transform(summary,norm['summary']))
    (out/'normalization.json').write_bytes(norm_path.read_bytes())
    base.save(out/'membership.json',dict(fold=fold,physical_events=groups,training_background_by_view=bg,training_legal_rows=legal,source_balance=weight_receipt,normalization_reused_from=base.relative(norm_path),normalization_sha256=base.sha(norm_path),normalization_fits=0))
    cfg=base.TRAINING; torch.manual_seed(cfg['seed']); rng=np.random.default_rng(cfg['seed'])
    model=models[kind]().cpu().train()
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    batch_size=cfg['event_batch_size']; batches=math.ceil(len(groups)/batch_size)
    start=time.perf_counter(); encoded=0; start_epoch=0; prior_seconds=0.
    if resume_from is not None:
        state=torch.load(resume_from,map_location='cpu',weights_only=False)
        assert (state['kind'],state['fold_id'],state['configuration'])==(kind,fold['fold_id'],cfg)
        assert state['normalization_sha256']==base.sha(norm_path)
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer'])
        rng.bit_generator.state=state['numpy_rng']; torch.set_rng_state(state['torch_rng'])
        start_epoch=state['epoch']; encoded=state['encoded_rows']; prior_seconds=state['fit_seconds']
        assert 0<=start_epoch<=cfg['epochs']
    with (out/'epochs.jsonl').open('x',encoding='utf-8') as log:
        for epoch in range(start_epoch+1,cfg['epochs']+1):
            tick=time.perf_counter(); order=rng.permutation(len(groups))
            backgrounds={v:np.array_split(rng.permutation(bg[v]),batches) for v in base.VIEWS}
            event_sum,background_sum=0.,0.
            for bi,offset in enumerate(range(0,len(groups),batch_size)):
                ids=order[offset:offset+batch_size]; selected=[groups[i] for i in ids]
                negatives={v:backgrounds[v][bi].tolist() for v in base.VIEWS}
                bw={v:[bg_weights[v][i] for i in negatives[v]] for v in base.VIEWS}
                optimizer.zero_grad(set_to_none=True)
                if kind=='dense': loss,event,background,count=dense_batch(model,x,z,windows,selected,negatives,old_loss,event_weights[ids],bw)
                else: loss,event,background,count=window_batch(model,x,z,windows,supervision,selected,negatives,event_weights[ids],bw)
                assert torch.isfinite(loss); loss.backward(); optimizer.step()
                encoded+=count; event_sum+=float(event.detach())*len(selected); background_sum+=float(background.detach())
            import json
            log.write(json.dumps(dict(epoch=epoch,event_loss=event_sum/len(groups),background_batch_mean=background_sum/batches,optimizer_steps=epoch*batches,physical_event_visits=len(groups),event_variant_visits=sum(len(g['variants']) for g in groups),epoch_seconds=time.perf_counter()-tick))+'\n'); log.flush()
            checkpoint_path=out/'latest_epoch.pt'
            torch.save(dict(kind=kind,fold_id=fold['fold_id'],configuration=cfg,epoch=epoch,
                model=model.state_dict(),optimizer=optimizer.state_dict(),numpy_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),encoded_rows=encoded,
                normalization_sha256=base.sha(norm_path),fit_seconds=prior_seconds+time.perf_counter()-start),
                out/'latest_epoch.tmp')
            (out/'latest_epoch.tmp').replace(checkpoint_path)
            if epoch%20==0: print(f'{kind} fold {fold["fold_id"]} epoch {epoch}/80 elapsed {time.perf_counter()-start:.1f}s',flush=True)
    fit_seconds=prior_seconds+time.perf_counter()-start
    checkpoint=dict(model_state_dict=model.state_dict(),classes=['table_contact','racket_hit','background'],architecture=type(model).__name__,seed=cfg['seed'],epoch=cfg['epochs'],held_out_family=fold['held_out_family'],training_views=list(base.VIEWS),objective='source_balanced')
    if kind=='window': checkpoint['location_classes']=['table_contact','racket_hit']
    torch.save(checkpoint,out/'model.pt')
    base.predict_held(model,kind,x,z,windows,fold,out)
    result=dict(kind=kind,fold_id=fold['fold_id'],held_out_family=fold['held_out_family'],physical_training_events=len(groups),event_variants=sum(len(g['variants']) for g in groups),source_balance=weight_receipt,epochs=cfg['epochs'],optimizer_steps=cfg['epochs']*batches,fit_seconds=fit_seconds,parameters=sum(p.numel() for p in model.parameters()),encoded_training_rows=encoded,model_sha256=base.sha(out/'model.pt'),normalization_sha256=base.sha(out/'normalization.json'),held_out_sha256=base.sha(out/'held_out.npz'))
    base.save(out/'fit_result.json',result)
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('--folds',required=True);p.add_argument('--worker',required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');a=p.parse_args()
    import torch
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    started=time.perf_counter(); wd=a.output/'workers'/a.worker;wd.mkdir(parents=True,exist_ok=False)
    status=dict(pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),command=sys.argv,completed=False,completed_fits=0,protected33_used=False,public15_used=False,external130_used=False,protocol_sha256=base.sha(EXP/'protocol_v001.json'),trainer_sha256=base.sha(Path(__file__)),base_trainer_sha256=base.sha(Path(base.__file__)))
    base.save(wd/'run_status.json',status)
    try:
        runtime=base.runtime_modules();receipts=[];checks=[]
        for kind in ('dense','window'):
            data=base.load_dataset(base.EXP/'runs/dataset_v002',kind)
            checks.append(check_reductions(data,kind,runtime));base.save(wd/'checks.json',checks)
            if a.check_only:continue
            for fid in map(int,a.folds.split(',')):
                fold=next(f for f in data[5] if f['fold_id']==fid)
                receipts.append(fit(data,kind,fold,a.output/kind/'folds'/f'{fid:02d}',runtime))
                status['completed_fits']=len(receipts);base.save(wd/'run_status.json',status)
        base.save(wd/'fit_receipts.json',receipts);status.update(completed=True,exit_code=0)
    except Exception:
        status.update(exit_code=1,error=traceback.format_exc());raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-started)
        base.save(wd/'run_status.json',status);(wd/'exit_code.txt').write_text(str(status['exit_code'])+'\n')

if __name__=='__main__': main()
