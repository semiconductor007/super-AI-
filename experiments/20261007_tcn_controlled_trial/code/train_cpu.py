"""CPU execution of the same fixed TCN comparison, using the frozen A0 cache.

No public GT selection. Checkpoints deliberately fail the production loader's
human-reviewed training gate: these are weak proxy experiments, not deployment.
"""
import argparse,os,random,sys,time
from pathlib import Path
import numpy as np
from common import EXP,ROOT,check_sources,dump,now,read,run_path,sha,verified_inputs
sys.path.insert(0,str(ROOT/'experiments/20261007_team_event_pilot/code'))
from interval_events import assignments,bag_nll_numpy,components,decode,frame_set,score
sys.path.insert(0,str(ROOT/'participant/pingpang'))
from participant.temporal_event_v1.features import make_windows

def aggregate(rows,predictions):
    ledger=[score(r,predictions[r['clip_id']]) for r in rows]
    counts={}
    for k in ('1','2'):
        counts[k]={field:sum(r['classes'][k][field] for r in ledger) for field in ('tp','fp','fn')}
        c=counts[k];den=2*c['tp']+c['fp']+c['fn'];c['f1']=2*c['tp']/den if den else None
    return dict(classes=counts,unknown_frames=sum(r['unknown_frames'] for r in ledger),total_frames=sum(r['total_frames'] for r in ledger),ignored_predictions=sum(len(r['ignored_unknown_indices']) for r in ledger),ledger=ledger,scope='Agent interval proxy event timing only; no exact-frame or spatial official accuracy')

def compile_supervision(row,torch,device,reviewed=False):
    bags=[]
    for group in components(row['events']):
        a,b,y=assignments(group);bags.append((a,b,torch.as_tensor(y,device=device),torch.arange(b-a+1,device=device)[None,:]))
    key='background_intervals' if reviewed else 'training_background_intervals'
    bg=sorted(frame_set(row[key],row['frames']))
    return bags,torch.tensor(bg,dtype=torch.long,device=device)

def loss(logits,supervision,torch):
    bags,bg=supervision;logp=torch.log_softmax(logits,dim=-1);terms=[]
    if bags:
        losses=[-torch.logsumexp(logp[a:b+1][frames,y].sum(1),dim=0) for a,b,y,frames in bags]
        terms.append(torch.stack(losses).mean())
    if len(bg):terms.append(-logp[bg,0].mean())
    if not terms:raise ValueError('Clip has no positive or background supervision')
    return sum(terms)

def torch_smoke(out):
    import torch
    from participant.temporal_event_v1.model import TemporalEventHead
    from interval_events import bag_nll_torch
    events=[dict(kind=1,a=1,b=3),dict(kind=2,a=3,b=4)]
    logits=torch.tensor([[.2,.1,-.1],[.1,.5,-.2],[.3,.1,.2],[.1,.4,.6],[.3,.2,.8],[.8,.1,.1]],dtype=torch.float64,requires_grad=True)
    values=bag_nll_torch(logits,events);expected=bag_nll_numpy(torch.softmax(logits,1).detach().numpy(),events)
    if not np.allclose(values.detach().numpy(),expected,atol=1e-10):raise RuntimeError('Torch interval loss differs from enumeration reference')
    values.sum().backward()
    if logits.grad is None or not torch.isfinite(logits.grad).all() or not logits.grad.abs().sum()>0:raise RuntimeError('Invalid interval gradient')
    row=dict(frames=6,events=events,training_background_intervals=[[0,0],[5,5]])
    before=loss(logits.detach(),compile_supervision(row,torch,'cpu'),torch).item()
    v=logits.detach().clone().requires_grad_();loss(v,compile_supervision(row,torch,'cpu'),torch).backward()
    after=loss(v.detach()-.001*v.grad,compile_supervision(row,torch,'cpu'),torch).item()
    if not after<before:raise RuntimeError('Descent step failed')
    head=TemporalEventHead();output=head(torch.randn(7,13,16));output.square().mean().backward()
    if output.shape!=(7,3) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()):raise RuntimeError('TCN gradient or output invalid')
    dump(out/'torch_smoke.json',dict(status='ok',torch_version=torch.__version__,joint_nll_reference=expected,gradient_descent_before=before,gradient_descent_after=after,parameters=sum(p.numel() for p in head.parameters()),device='cpu'))

def load_cache(cache,p,training,holdout,torch,device):
    index=read(cache/'index.json')
    if index['status']!='ok' or index['protocol_sha256']!=sha(EXP/'protocol.json') or index['source_lock_sha256']!=sha(EXP/'analysis/source_lock.json'):raise ValueError('Cache provenance changed')
    if index['input_source']!='actual_frozen_A0_ball_table_pose_no_annotation_positions':raise ValueError('Not actual A0 inputs')
    if sha(cache/'identity.json')!=index['identity_sha256']:raise ValueError('Cache identity changed')
    byid={r['clip_id']:r for r in index['clips']};data={};quality=[]
    required={r['clip_id'] for r in training+holdout}
    if len(byid)!=len(index['clips']) or set(byid)!=required:raise ValueError('Incomplete or duplicate cache clip set')
    for row in training+holdout:
        cid=row['clip_id'];entry=byid[cid];path=(cache/entry['path']).resolve()
        if not path.is_relative_to(cache.resolve()) or sha(path)!=entry['sha256']:raise ValueError('Cache file identity mismatch: '+cid)
        value=read(path)
        if value['clip_id']!=cid or value['video_sha256']!=row['video_sha256'] or value['timestamps_seconds']!=row['timestamps_seconds'] or len(value['track'])!=row['frames']:raise ValueError('Cache not aligned to labels: '+cid)
        x,xy,known=make_windows(value['track'],value['timestamps_seconds'],value['width'],value['height'],value['table_bounds'])
        # Missing coordinates stay in the model/scoring; do not discard hard events.
        data[cid]=dict(x=torch.as_tensor(x,device=device),supervision=compile_supervision(row,torch,device,reviewed='inspected_ranges' in row),value=value)
        quality.append(dict(clip_id=cid,frames=len(x),coordinate_known_frames=int(known.sum()),observed_frames=sum(f['visible'] for f in value['track']),positive_bags_without_known_center=sum(not known[e['a']:e['b']+1].any() for e in row['events']),table_known=value['table_bounds'] is not None))
    return data,quality

def probabilities(model,rows,data,torch):
    model.eval();result={}
    with torch.no_grad():
        for r in rows:result[r['clip_id']]=torch.softmax(model(data[r['clip_id']]['x']),dim=1).cpu().numpy()
    return result

def predictions(rows,prob,threshold):
    return {r['clip_id']:decode(prob[r['clip_id']],r['timestamps_seconds'],(threshold,threshold),.04) for r in rows}

def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    parser=argparse.ArgumentParser();parser.add_argument('--run',required=True);parser.add_argument('--cache',default='a0_inputs_v1');parser.add_argument('--smoke-only',action='store_true');a=parser.parse_args()
    out=run_path(a.run);out.mkdir(parents=True,exist_ok=False);started=now();timer=time.perf_counter();completed=[]
    dump(out/'run_status.json',dict(status='preflight',pid=os.getpid(),started_at=started,completed_runs=[]))
    try:
        p,training,holdout,_=verified_inputs();check_sources()
        dump(out/'runtime_identity.json',dict(training_device='cpu',mkldnn_enabled=False,training_entry=__file__,training_entry_sha256=sha(Path(__file__)),protocol_sha256=sha(EXP/'protocol.json'),reuse_frozen_gpu_detector_cache=True,architecture_loss_split_optimizer_seeds_unchanged=True))
        if not p['training_allowed']:raise ValueError('Training gate closed')
        torch_smoke(out)
        if a.smoke_only:
            dump(out/'run_status.json',dict(status='ok',exit_code=0,pid=os.getpid(),started_at=started,finished_at=now(),smoke_only=True));return
        import torch
        from participant.temporal_event_v1.model import ARCHITECTURE,TemporalEventHead
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
        device='cpu';torch.set_num_threads(4);torch.backends.mkldnn.enabled=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
        torch.use_deterministic_algorithms(True)
        cache=run_path(a.cache);data,quality=load_cache(cache,p,training,holdout,torch,device);dump(out/'input_quality.json',quality)
        dev=[r for r in holdout if r['split']=='development_proxy'];confirm=[r for r in holdout if r['split']=='confirmation_proxy']
        baseline={r['clip_id']:data[r['clip_id']]['value']['baseline_predictions'] for r in holdout}
        dump(out/'baseline.json',dict(development=aggregate(dev,baseline),confirmation=aggregate(confirm,baseline),note='A0 outputs bounce only; racket zero is not a competitor metric'))
        provenance=dict(status='weak_proxy_training_complete',label_sha256=p['training_manifest_sha256'],split_sha256=sha(EXP/'protocol.json'),source_inventory_sha256=p['inventory_sha256'],reviewed_holdout_sha256=p['reviewed_holdout_sha256'],cache_index_sha256=sha(cache/'index.json'),source_lock_sha256=p['source_lock_sha256'],independent_human_verified=False,production_ready=False,training_device='cpu',mkldnn_enabled=False,training_entry_sha256=sha(Path(__file__)))
        comparison=[]
        for arm in p['train_arms']:
            selected=[r for r in training if arm=='primary_CE_plus_weak_ABD' or r['assignment'] in ('C','E')]
            for seed in p['seeds']:
                name=f'{arm}_seed{seed}';dest=out/name;dest.mkdir();random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
                rng=random.Random(seed);model=TemporalEventHead().to(device);optimizer=torch.optim.AdamW(model.parameters(),lr=p['learning_rate'],weight_decay=p['weight_decay'])
                best=float('inf');best_epoch=None;history=[];updates=0
                for epoch in range(1,p['epochs']+1):
                    model.train();order=list(selected);rng.shuffle(order);training_loss=[]
                    for row in order:
                        item=data[row['clip_id']];optimizer.zero_grad(set_to_none=True)
                        value=loss(model(item['x']),item['supervision'],torch)*row['training_weight']
                        if not torch.isfinite(value):
                            dump(dest/'failure_diagnostic.json',dict(epoch=epoch,clip_id=row['clip_id'],stage='forward_or_loss',input_finite=bool(torch.isfinite(item['x']).all()),parameter_finite={k:bool(torch.isfinite(v).all()) for k,v in model.named_parameters()}))
                            raise RuntimeError(f'Nonfinite training loss at epoch {epoch} clip {row["clip_id"]}')
                        value.backward();norm=torch.nn.utils.clip_grad_norm_(model.parameters(),5.0)
                        if not torch.isfinite(norm):
                            dump(dest/'failure_diagnostic.json',dict(epoch=epoch,clip_id=row['clip_id'],stage='gradient',parameter_finite={k:bool(torch.isfinite(v).all()) for k,v in model.named_parameters()},gradient_finite={k:bool(torch.isfinite(v.grad).all()) for k,v in model.named_parameters()}))
                            raise RuntimeError(f'Nonfinite gradient at epoch {epoch} clip {row["clip_id"]}')
                        optimizer.step();updates+=1;training_loss.append(float(value.detach()))
                    record=dict(epoch=epoch,mean_weighted_clip_loss=float(np.mean(training_loss)),optimizer_updates=updates)
                    if epoch%5==0:
                        model.eval()
                        with torch.no_grad():dev_loss=float(np.mean([float(loss(model(data[r['clip_id']]['x']),data[r['clip_id']]['supervision'],torch)) for r in dev]))
                        record['development_loss']=dev_loss
                        if dev_loss<best:
                            best=dev_loss;best_epoch=epoch
                            torch.save(dict(architecture=ARCHITECTURE,state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},provenance=provenance,arm=arm,seed=seed,epoch=epoch,checkpoint_criterion='minimum_full_review_development_NLL',development_loss=dev_loss),dest/'best.pth')
                        print(name,'epoch',epoch,'dev_loss',round(dev_loss,5),'best_epoch',best_epoch,flush=True)
                    history.append(record);dump(dest/'history.json',history)
                    dump(out/'run_status.json',dict(status='training',pid=os.getpid(),started_at=started,active_run=name,epoch=epoch,completed_runs=completed))
                checkpoint=torch.load(dest/'best.pth',map_location='cpu',weights_only=False);model.load_state_dict(checkpoint['state_dict'])
                dev_prob=probabilities(model,dev,data,torch);sweep=[]
                for threshold in p['decoder_thresholds']:
                    metric=aggregate(dev,predictions(dev,dev_prob,threshold));sweep.append(dict(threshold=threshold,bounce_f1=metric['classes']['1']['f1'],metrics=metric))
                chosen=max(sweep,key=lambda r:(r['bounce_f1'] if r['bounce_f1'] is not None else -1,r['threshold']))
                threshold=chosen['threshold'];confirm_prob=probabilities(model,confirm,data,torch)
                dev_predictions=predictions(dev,dev_prob,threshold);confirm_predictions=predictions(confirm,confirm_prob,threshold)
                result=dict(arm=arm,seed=seed,training_device='cpu',mkldnn_enabled=False,trained_epochs=p['epochs'],checkpoint_epoch=best_epoch,optimizer_updates=updates,training_clips=len(selected),training_weight_policy='CE=1 ABD=0.25 B positive-only',threshold=threshold,development=aggregate(dev,dev_predictions),confirmation=aggregate(confirm,confirm_predictions),checkpoint_sha256=sha(dest/'best.pth'),provenance=provenance,adoption_decision='Not adopted; agent proxy only, official full inference and independent labels unverified')
                dump(dest/'threshold_sweep.json',sweep);dump(dest/'metrics.json',result)
                dump(dest/'predictions.json',dict(development=dev_predictions,confirmation=confirm_predictions))
                np.savez_compressed(dest/'probabilities.npz',**{cid:prob for cid,prob in {**dev_prob,**confirm_prob}.items()})
                comparison.append(dict(arm=arm,seed=seed,checkpoint_epoch=best_epoch,threshold=threshold,development_bounce=result['development']['classes']['1'],confirmation_bounce=result['confirmation']['classes']['1'],confirmation_racket=result['confirmation']['classes']['2'],metrics_path=f'{name}/metrics.json'))
                completed.append(dict(name=name,metrics_sha256=sha(dest/'metrics.json')));dump(out/'summary.json',dict(runs=completed,production_ready=False,conclusion='Compare all seeds to A0; no seed/arm selection by confirmation; no official score claimed'))
                dump(out/'comparison.json',dict(baseline_development=aggregate(dev,baseline)['classes']['1'],baseline_confirmation=aggregate(confirm,baseline)['classes']['1'],runs=comparison,scope='Agent proxy, no adoption or official score'))
        dump(out/'run_status.json',dict(status='ok',exit_code=0,pid=os.getpid(),started_at=started,finished_at=now(),elapsed_seconds=time.perf_counter()-timer,completed_runs=completed,production_ready=False))
    except Exception as exc:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,pid=os.getpid(),started_at=started,finished_at=now(),completed_runs=completed,error=repr(exc)));raise
if __name__=='__main__':main()
