"""Fixed OSNet pilot: per-video CE heads and within-video hard triplets, train-side calibration only."""
import argparse, collections, datetime, hashlib, importlib.util, json, math, os, pathlib, random, sys, time
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.nn import functional as F

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def hard_triplet(features, labels, margin=.3):
    features=F.normalize(features.float(),dim=1)
    distance=torch.cdist(features,features,p=2)
    positive=labels[:,None].eq(labels[None,:]) & ~torch.eye(len(labels),dtype=torch.bool,device=labels.device)
    negative=~labels[:,None].eq(labels[None,:])
    valid=positive.any(1) & negative.any(1)
    assert valid.all(), 'Every anchor needs another positive and a same-video negative'
    hardest_positive=distance.masked_fill(~positive,-1).max(1).values
    hardest_negative=distance.masked_fill(~negative,float('inf')).min(1).values
    return F.relu(hardest_positive-hardest_negative+margin).mean()

def image_tensor(path, rng=None):
    with Image.open(path) as source: image=source.convert('RGB')
    assert image.size==(128,256)
    if rng is not None:
        if rng.random()<.5: image=image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        image=ImageEnhance.Brightness(image).enhance(rng.uniform(.85,1.15))
        image=ImageEnhance.Contrast(image).enhance(rng.uniform(.85,1.15))
        image=ImageEnhance.Color(image).enhance(rng.uniform(.85,1.15))
    array=np.asarray(image,np.float32).transpose(2,0,1)/255.
    array=(array-np.asarray([.485,.456,.406],np.float32)[:,None,None])/np.asarray([.229,.224,.225],np.float32)[:,None,None]
    return torch.from_numpy(np.ascontiguousarray(array))

def groups_for(rows):
    groups=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in rows:
        if r['subset']=='train': groups[r['video_id']][r['track_id']].append(r)
    return {v:{identity:items for identity,items in identities.items() if len(items)>=2}
        for v,identities in groups.items() if sum(len(items)>=2 for items in identities.values())>=2}

def draw_batch(groups, rng):
    videos=sorted(groups)
    weights=[sum(map(len,groups[v].values())) for v in videos]
    video=rng.choices(videos,weights=weights,k=1)[0]
    ids=sorted(groups[video]); selected=rng.sample(ids,min(4,len(ids)))
    batch=[]; labels=[]
    for identity in selected:
        candidates=groups[video][identity]
        picked=rng.sample(candidates,4) if len(candidates)>=4 else rng.choices(candidates,k=4)
        batch.extend(picked); labels.extend([ids.index(identity)]*4)
    assert len({r['video_id'] for r in batch})==1
    assert len(set(labels))>=2
    return video,batch,labels

@torch.no_grad()
def retrieval(model, rows, queries, device):
    model.eval(); vectors=[]
    for start in range(0,len(rows),64):
        batch=torch.stack([image_tensor(r['crop']) for r in rows[start:start+64]]).to(device)
        value=model(batch)
        vectors.append(F.normalize(value.float(),dim=1).cpu().numpy())
    vectors=np.concatenate(vectors); paths={r['crop']:i for i,r in enumerate(rows)}
    results=[]
    for q in queries:
        similarities=vectors[[paths[p] for p in q['gallery']]]@vectors[paths[q['query']]]
        correct=np.asarray(q['gallery_track_ids'])==q['track_id']
        correct=correct[np.argsort(-similarities,kind='stable')]
        assert correct.any()
        precision=np.cumsum(correct)/(np.arange(len(correct))+1)
        results.append({'video_id':q['video_id'],'track_id':q['track_id'],'rank1':bool(correct[0]),
            'AP':float((precision*correct).sum()/correct.sum())})
    return {'rank1':float(np.mean([r['rank1'] for r in results])),
        'mAP':float(np.mean([r['AP'] for r in results])),'queries':len(results),'per_query':results}

def load_author(source, checkpoint):
    spec=importlib.util.spec_from_file_location('author_osnet',source)
    author=importlib.util.module_from_spec(spec); spec.loader.exec_module(author)
    checkpoint=torch.load(str(checkpoint),map_location='cpu',weights_only=True)
    weights=checkpoint.get('state_dict',checkpoint)
    weights={k.removeprefix('module.'):v for k,v in weights.items()}
    model=author.osnet_x0_25(num_classes=weights['classifier.weight'].shape[0],pretrained=False,loss='triplet')
    model.load_state_dict(weights,strict=True)
    for p in model.classifier.parameters(): p.requires_grad=False
    return model

def smoke(a, rows, groups):
    rng=random.Random(20261016)
    sampled=[draw_batch(groups,rng) for _ in range(100)]
    assert all(len({r['video_id'] for r in b})==1 for _,b,_ in sampled)
    good=torch.tensor([[1.,0.],[.99,.01],[-1.,0.],[-.99,.01]],requires_grad=True)
    labels=torch.tensor([0,0,1,1]); loss=hard_triplet(good,labels)
    assert float(loss)==0
    bad=torch.tensor([[1.,0.],[-1.,0.],[.99,.01],[-.99,.01]],requires_grad=True)
    bad_loss=hard_triplet(bad,labels); assert float(bad_loss)>.3
    bad_loss.backward(); assert torch.isfinite(bad.grad).all()
    model=load_author(a.source,a.initial); model.eval()
    video,batch,_=sampled[0]
    with torch.no_grad(): feature=model(torch.stack([image_tensor(r['crop']) for r in batch[:2]]))
    assert feature.shape==(2,512) and torch.isfinite(feature).all()
    report={'mode':'CPU structural smoke, not training run','sampler_batches':100,'no_cross_video_negative':True,
        'triplet_known_answers':True,'strict_author_load':True,'crop_forward_shape':list(feature.shape),
        'train_rows':sum(r['subset']=='train' for r in rows),'eligible_videos':len(groups),
        'eligible_train_ids':sum(map(len,groups.values())),'source_sha256':sha(a.source),'initial_sha256':sha(a.initial)}
    save(a.output/'smoke.json',report); print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    process={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',process)
    try:
        assert torch.__version__.split('+')[0]=='2.1.2' and np.__version__=='1.26.4'
        torch.set_num_threads(4); torch.manual_seed(20261016); random.seed(20261016); np.random.seed(20261016)
        assert sha(a.initial)=='6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99'
        verification=json.loads((a.data/'verification.json').read_text(encoding='utf-8'))
        assert not verification['dev_or_holdout_used']
        rows=[json.loads(s) for s in (a.data/'crops.jsonl').read_text(encoding='utf-8').splitlines()]
        for i,r in enumerate(rows):
            assert sha(pathlib.Path(r['crop']))==r['sha256']
            if i%4000==0: print('Verified crop hashes',i,'/',len(rows),flush=True)
        groups=groups_for(rows)
        if a.smoke:
            smoke(a,rows,groups); process['exit_code']=0; return
        assert torch.cuda.is_available(),'No GPU: do not silently run this pilot on CPU'
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        device=torch.device('cuda:0')
        validation=[r for r in rows if r['subset']=='val']
        fit_games={r['game'] for r in rows if r['subset']=='train'}; cal_games={r['game'] for r in validation}
        assert len(fit_games)==18 and len(cal_games)==6 and not fit_games.intersection(cal_games)
        queries=json.loads((a.data/'calibration_queries.json').read_text(encoding='utf-8'))
        bypath={r['crop']:r for r in validation}
        for q in queries:
            query=bypath[q['query']]
            assert query['video_id']==q['video_id'] and query['track_id']==q['track_id']
            for path,identity in zip(q['gallery'],q['gallery_track_ids']):
                other=bypath[path]
                assert other['video_id']==q['video_id'] and other['track_id']==identity
                assert abs(other['frame_id']-query['frame_id'])>=90
        model=load_author(a.source,a.initial).to(device)
        videos=sorted(groups)
        heads=nn.ModuleList([nn.Linear(512,len(groups[v])) for v in videos]).to(device)
        for head in heads:
            nn.init.normal_(head.weight,std=.001); nn.init.zeros_(head.bias)
        optimizer=torch.optim.AdamW([{'params':[p for p in model.parameters() if p.requires_grad],'lr':3e-5},
            {'params':heads.parameters(),'lr':3e-4}],weight_decay=5e-4)
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=20,eta_min=1e-6)
        steps=math.ceil(sum(len(items) for ids in groups.values() for items in ids.values())/16)
        protocol={'source':str(a.source.resolve()),'source_sha256':sha(a.source),'initial_sha256':sha(a.initial),
            'data_crops_sha256':sha(a.data/'crops.jsonl'),'queries_sha256':sha(a.data/'calibration_queries.json'),
            'script_sha256':sha(pathlib.Path(__file__)),'fit_games':sorted(fit_games),'cal_games':sorted(cal_games),
            'epochs':20,'steps_per_epoch':steps,'batch':'up to4 identities x4 images, all from same video; at least2 distinct IDs',
            'backbone_lr':3e-5,'head_lr':3e-4,'optimizer':'AdamW','weight_decay':5e-4,'scheduler':'cosine20',
            'loss':'per-video head CE(label_smoothing=.1) +.7*unit-Euclidean batch-hard triplet(margin=.3)',
            'seed':20261016,'augmentation':'flip.5, brightness/contrast/color[.85,1.15]',
            'checkpoint_selection':'maximum mAP on fixed6 train-side calibration, including epoch0; no dev/holdout',
            'GPU':torch.cuda.get_device_name(0),'torch':torch.__version__,'numpy':np.__version__,
            'our_training_runs':1,'uses_original_dev_or_holdout':False,'frame_id_gap_in_calibration':90}
        save(a.output/'protocol.json',protocol)
        baseline=retrieval(model,validation,queries,device); save(a.output/'calibration_epoch00.json',baseline)
        best=baseline['mAP']; best_epoch=0
        state={k:v.detach().cpu() for k,v in model.state_dict().items()}
        torch.save({'state_dict':state,'epoch':0,'calibration_mAP':best},a.output/'best.pth')
        rng=random.Random(20261016); history=[]
        for epoch in range(1,21):
            model.train(); heads.train(); losses=[]; start=time.perf_counter()
            for step in range(steps):
                video,batch,labels=draw_batch(groups,rng)
                images=torch.stack([image_tensor(r['crop'],rng) for r in batch]).to(device)
                labels=torch.tensor(labels,dtype=torch.long,device=device)
                optimizer.zero_grad(set_to_none=True)
                _,features=model(images)
                logits=heads[videos.index(video)](features)
                ce=F.cross_entropy(logits,labels,label_smoothing=.1); triplet=hard_triplet(features,labels)
                loss=ce+.7*triplet; assert torch.isfinite(loss)
                loss.backward(); nn.utils.clip_grad_norm_([*model.parameters(),*heads.parameters()],10.)
                optimizer.step(); losses.append([float(loss),float(ce),float(triplet)])
                if step%200==0: print('epoch',epoch,'step',step,'/',steps,'loss',losses[-1],flush=True)
            scheduler.step(); cal=retrieval(model,validation,queries,device)
            save(a.output/f'calibration_epoch{epoch:02d}.json',cal)
            entry={'epoch':epoch,'mean_loss_CE_triplet':np.mean(losses,axis=0).tolist(),'rank1':cal['rank1'],'mAP':cal['mAP'],
                'seconds':time.perf_counter()-start,'peak_GPU_bytes':torch.cuda.max_memory_allocated()}
            history.append(entry); save(a.output/'history.json',history)
            if cal['mAP']>best:
                best=cal['mAP']; best_epoch=epoch
                # Preserve CPU copies without moving the live model/optimizer between devices.
                state={k:v.detach().cpu() for k,v in model.state_dict().items()}
                torch.save({'state_dict':state,'epoch':epoch,'calibration_mAP':best},a.output/'best.pth')
            print(json.dumps(entry,ensure_ascii=False),flush=True)
        save(a.output/'checkpoint.json',{'path':str(a.output/'best.pth'),'sha256':sha(a.output/'best.pth'),
            'best_epoch':best_epoch,'baseline_mAP':baseline['mAP'],'best_mAP':best,'completed_epochs':20,
            'improved_train_side_calibration':best_epoch>0,'MOT_dev_not_yet_tested':True})
        assert sha(pathlib.Path(__file__))==protocol['script_sha256']
        assert sha(a.source)==protocol['source_sha256'] and sha(a.initial)==protocol['initial_sha256']
        assert sha(a.data/'crops.jsonl')==protocol['data_crops_sha256']
        process['exit_code']=0
    except BaseException:
        process['exit_code']=1
        raise
    finally:
        process['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',process)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['data','source','initial','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    p.add_argument('--smoke',action='store_true')
    main(p.parse_args())
