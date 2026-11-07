"""One all-development fit of the original pose head; numerical checks, no F1."""
import argparse
from collections import Counter
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import traceback
import numpy as np

EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
OLD=ROOT/'experiments/20261107_pose_event_evidence'
INNER=EXP/'versions/v001/participant/pingpang/participant'
PACKAGE=INNER/'pose_gap_v001'
DATA=OLD/'runs/dataset_v001'
POSE=OLD/'runs/server_missing_pose_v001/extracted/runs/probe_v001/pose_outputs.jsonl'
EXTENDED=OLD/'runs/missing_pose_evaluation_v001/extended_pose_index.json'
DENSE=ROOT/'experiments/20261105_coverage_aware_events/runs/dataset_v001'
PROTOCOL=EXP/'deployment_protocol_v001.json'
WEIGHTS=EXP/'weights/pose_gap_v001/head.json'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x):
    p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(x,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);value=importlib.util.module_from_spec(spec);sys.modules[name]=value;spec.loader.exec_module(value);return value
def helpers():return module('pose_deployment_original_train',OLD/'code/train_evaluate.py')

def prepare():
    t=helpers();index,summary,people,reliability,folds=t.load_data()
    allowed=set(read(t.ref.ALLOWED)['video_ids'])
    assert len(allowed)==121 and all(r['video_id'] in allowed for r in index)
    train=[i for i,r in enumerate(index) if r['label']>=0]
    assert len(train)==796 and len({index[i]['source_family'] for i in train})==10
    cfg=read(OLD/'protocol_v001.json')['training'];t.training_weights(index,train)
    source=t.PACKAGE
    assert sha(PACKAGE/'features.py')==sha(source/'features.py')
    paths=[Path(__file__),PACKAGE/'head.py',PACKAGE/'features.py',source/'model.py',source/'features.py',
        OLD/'code/train_evaluate.py',OLD/'protocol_v001.json',OLD/'analysis/dataset_inventory_v001.json',
        DATA/'index.jsonl',DATA/'persons.jsonl',DATA/'summary44.npz',DATA/'folds.json',t.ref.ALLOWED,
        EXTENDED,POSE,DENSE/'features.npz',DENSE/'index.jsonl',OLD/'runs/missing_pose_evaluation_v001/input_seal.json']
    paths += sorted((t.ref.RUNTIME/'participant/event_decision_v001').glob('*.py'))
    paths += [t.ref.RUNTIME/'participant/event_decision_v001/trajectory_features.py',ROOT/'experiments/20261105_coverage_aware_events/code/train_dense_context.py']
    protocol=dict(schema='pose_gap_deployment.v1',frozen_utc=datetime.now(timezone.utc).isoformat(),
        role='Deployment fit on all original legal development rows; not source-held-out evidence.',
        model=dict(arm='trajectory_pose',parameters=2123,classes=['table_contact','racket_hit','background']),
        training=dict(cfg,fits=1),rows=dict(original=921,legal_training=796,excluded=125,
            additional263_used_for_training=False,numerical_check_rows=1184),
        normalization='Original validity-aware trajectory_features.fit_statistics on796 legal rows, unweighted as original implementation; no fitted pose normalization.',
        weighting='Original training_weights: equal total per source, equal group within source, duplicate rows share group mass; no class balancing.',
        decision='Has valid exact-frame pose and p(racket_hit)>0.5; background/empty pose keep.',
        numeric_gate=dict(probability_absolute_tolerance=2e-6,all1184_rejection_decisions_exact=True,
            checks=['Torch versus NumPy','batch partition','person permutation','empty/invalid pose keep','strict0.5/background keep']),
        operations=dict(fits=1,epochs=80,public_training=0,protected33_used=False,new_visual_forwards=0,new_F1_scoring=0,ssh=0),
        inputs_and_sources_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in set(paths)})
    save(PROTOCOL,protocol)
    print(json.dumps(dict(prepared=True,protocol_sha256=sha(PROTOCOL),train_rows=len(train))))

def verification_data(t,index,summary,people,reliability):
    ext=read(EXTENDED);assert len(ext)==1184 and ext[:921]==index
    extra=ext[921:];allowed=set(read(t.ref.ALLOWED)['video_ids'])
    assert all(r['video_id'] in allowed and 'label' not in r for r in extra)
    raw={r['candidate_id']:r for r in lines(POSE)};assert set(raw)=={r['candidate_id'] for r in extra}
    f=module('pose_deployment_person_features',PACKAGE/'features.py')
    xx=[];ww=[]
    for row in extra:
        r=raw[row['candidate_id']]
        assert all(r[k]==row[k] for k in ('video_id','native_frame_id','pts_seconds','width','height','ball'))
        p=r['raw'];people_row=[dict(box_xyxy=p['boxes'][i],score=p['scores'][i],keypoints=p['keypoints'][i],keypoint_scores=p['keypoints_scores'][i]) for i in range(r['person_count'])]
        x,w=f.person_features(row,people_row);xx.append(x);ww.append(w)
    old_counts=(reliability>0).sum(1)
    xx=[people[i,:n] for i,n in enumerate(old_counts)]+xx
    ww=[reliability[i,:n] for i,n in enumerate(old_counts)]+ww
    x,w=f.pad_persons(xx,ww)
    with np.load(DENSE/'features.npz',allow_pickle=False) as a:new_summary=a['summary'][[r['summary_source_row_index'] for r in extra]]
    return np.concatenate((summary,new_summary)),x,w

def execute(run):
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    protocol=read(PROTOCOL)
    for path,digest in protocol['inputs_and_sources_sha256'].items():assert sha(ROOT/path)==digest,path
    save(run/'input_seal.json',dict(protocol_sha256=sha(PROTOCOL),inputs=protocol['inputs_and_sources_sha256']))
    t=helpers();index,summary,people,reliability,_=t.load_data()
    train=np.asarray([i for i,r in enumerate(index) if r['label']>=0],dtype=np.int64);assert len(train)==796
    trajectory=t.ref.runtime_modules()[2]
    norm=trajectory.fit_statistics(summary[train]);z=torch.from_numpy(trajectory.transform(summary,norm))
    x=torch.from_numpy(people);w=torch.from_numpy(reliability)
    sample_weights=t.training_weights(index,train);weights=torch.from_numpy(sample_weights)
    labels=torch.tensor([r['label'] for r in index],dtype=torch.long)
    save(run/'normalization.json',norm)
    save(run/'training_membership.json',dict(rows=train.tolist(),weights=sample_weights.tolist(),source_families=sorted({index[i]['source_family'] for i in train}),
        groups=len({index[i]['group_id'] for i in train}),held_out_family=None,additional263_training_rows=0))
    cfg=protocol['training'];torch.manual_seed(cfg['seed']);rng=np.random.default_rng(cfg['seed'])
    mm=t.module('pose_deployment_original_model',t.PACKAGE/'model.py')
    model=mm.PoseEventModel(use_pose=True).cpu().train();assert sum(p.numel() for p in model.parameters())==2123
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['learning_rate'],weight_decay=cfg['weight_decay'])
    started=time.perf_counter();steps=0
    with (run/'epochs.jsonl').open('x',encoding='utf-8') as log:
        for epoch in range(1,cfg['epochs']+1):
            order=rng.permutation(len(train));total=0.
            for s in range(0,len(train),cfg['batch_size']):
                local=order[s:s+cfg['batch_size']];rows=train[local];opt.zero_grad(set_to_none=True)
                logits=model(z[rows],x[rows],w[rows]);ce=torch.nn.functional.cross_entropy(logits,labels[rows],reduction='none')
                weighted=(ce*weights[local]).sum();loss=weighted*len(train)/len(rows);assert torch.isfinite(loss)
                loss.backward();opt.step();total+=float(weighted.detach());steps+=1
            log.write(json.dumps(dict(epoch=epoch,online_weighted_ce=total,optimizer_steps=steps))+'\n');log.flush()
    fit_seconds=time.perf_counter()-started
    model.eval();torch.save(dict(model_state_dict=model.state_dict(),use_pose=True,epoch=80,seed=cfg['seed'],held_out_family=None),run/'model.pt')
    fit_receipt=dict(fits_completed=1,epochs=80,parameters=2123,training_rows=796,optimizer_steps=steps,fit_seconds=fit_seconds,checkpoint_sha256=sha(run/'model.pt'))
    save(run/'fit_result.json',fit_receipt)
    asset=dict(schema='pose_gap_numpy_head.v1',parameters=2123,classes=protocol['model']['classes'],normalization=norm,
        state_dict={k:v.detach().cpu().numpy().tolist() for k,v in model.state_dict().items()},
        provenance=dict(protocol_sha256=sha(PROTOCOL),original_feature_sha256=sha(t.PACKAGE/'features.py'),original_model_sha256=sha(t.PACKAGE/'model.py'),
            original_training_source_sha256=sha(OLD/'code/train_evaluate.py'),normalization_source_sha256=sha(t.ref.RUNTIME/'participant/event_decision_v001/trajectory_features.py'),
            checkpoint_sha256=sha(run/'model.pt'),epochs=80,seed=cfg['seed'],training_rows=796,role='all-legal-development deployment fit; no OOF or F1 claim'))
    save(WEIGHTS,asset)
    verify(run,t,index,summary,people,reliability,trajectory,mm,model,norm,protocol,fit_receipt)

def verify(run,t,index,summary,people,reliability,trajectory,mm,model,norm,protocol,fit_receipt):
    import torch
    # Load package as sibling of the existing participant modules without copying
    # parent inference code; the final packet contains those parent modules.
    import participant
    participant.__path__.append(str(INNER))
    from participant.pose_gap_v001.head import PoseHead,rejection_mask
    head=PoseHead(WEIGHTS)
    vs,vx,vw=verification_data(t,index,summary,people,reliability)
    assert vs.shape==(1184,44)
    vz=torch.from_numpy(trajectory.transform(vs,norm))
    with torch.inference_mode():
        reference_logits=torch.cat([model(vz[s:s+128],torch.from_numpy(vx[s:s+128]),torch.from_numpy(vw[s:s+128])) for s in range(0,1184,128)]).numpy()
        reference_probs=torch.softmax(torch.from_numpy(reference_logits),-1).numpy()
    actual=head.predict_features(vs,vx,vw)
    tolerance=protocol['numeric_gate']['probability_absolute_tolerance']
    def diff(a,b):return float(np.max(np.abs(a-b))) if np.size(a) else 0.
    probability_error=diff(actual['probabilities'],reference_probs)
    assert probability_error<=tolerance
    assert np.array_equal(actual['reject'],mm.rejection_mask(reference_probs,vw.sum(1)>0))
    batched=np.concatenate([head.predict_features(vs[s:s+17],vx[s:s+17],vw[s:s+17])['probabilities'] for s in range(0,1184,17)])
    permuted=head.predict_features(vs,vx[:,::-1],vw[:,::-1])
    assert diff(batched,actual['probabilities'])<=tolerance and diff(permuted['probabilities'],actual['probabilities'])<=tolerance
    assert np.array_equal(permuted['reject'],actual['reject']) and np.array_equal(rejection_mask(batched,actual['has_pose']),actual['reject'])
    empty=head.predict_features(vs[:3],np.zeros((3,0,57),dtype=np.float32),np.zeros((3,0),dtype=np.float32))
    assert not empty['has_pose'].any() and not empty['reject'].any()
    raw_empty=head.predict(vs[:1],[index[0]],[[]]);assert not raw_empty['reject'].any()
    invalid_person=dict(box_xyxy=[0,0,0,0],score=.9,keypoints=np.zeros((17,3)).tolist(),keypoint_scores=np.zeros(17).tolist())
    invalid=head.predict(vs[:1],[index[0]],[[invalid_person]]);assert not invalid['has_pose'].any() and not invalid['reject'].any()
    zero=head.predict(np.zeros((0,44)),[],[]);assert zero['probabilities'].shape==(0,3)
    gate=rejection_mask(np.array([[.2,.5,.3],[.1,.500001,.399999],[.1,.2,.7],[.1,.8,.1]]),np.array([True,True,True,False]))
    assert gate.tolist()==[False,True,False,False]
    np.save(run/'numpy_probabilities_numeric_only.npy',actual['probabilities'])
    check=dict(passed=True,rows=1184,old921_plus_extra263=True,torch_numpy_probability_max_abs=probability_error,
        torch_numpy_logit_max_abs=diff(actual['logits'],reference_logits),batch17_probability_max_abs=diff(batched,actual['probabilities']),
        person_permutation_probability_max_abs=diff(permuted['probabilities'],actual['probabilities']),all_rejection_decisions_exact=True,
        empty_pose_kept=True,invalid_person_kept=True,empty_batch_passed=True,strict_half_background_and_no_pose_gate_passed=True,
        probability_tolerance=tolerance,visual_model_forwards=0,new_F1_scoring=0,weights_sha256=sha(WEIGHTS))
    save(run/'numeric_checks.json',check)
    result=dict(fit=fit_receipt,checks=check,protocol_sha256=sha(PROTOCOL),weights_path=WEIGHTS.relative_to(ROOT).as_posix(),weights_sha256=sha(WEIGHTS),
        source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),PACKAGE/'head.py',PACKAGE/'features.py')},
        independent_validation=False,deployment_fit_is_not_OOF=True,additional263_training_rows=0,public_training=0,protected33_used=False,ssh=0)
    save(run/'report.json',result);save(EXP/'analysis/pose_deployment_v001.json',result)
    print(json.dumps(result),flush=True)

def verify_only(run):
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
    original=EXP/'runs/pose_deployment_v001';receipt=read(original/'fit_result.json')
    assert receipt['fits_completed']==1 and sha(original/'model.pt')==receipt['checkpoint_sha256']
    protocol=read(PROTOCOL);seal=read(original/'input_seal.json');assert seal['protocol_sha256']==sha(PROTOCOL)
    # Only newly added wrapper/analysis code changed after the failed empty-batch
    # check. Every original data, feature, model and normalization source stays sealed.
    mutable={Path(__file__).relative_to(ROOT).as_posix(),(PACKAGE/'head.py').relative_to(ROOT).as_posix()}
    for path,digest in protocol['inputs_and_sources_sha256'].items():
        if path not in mutable:assert sha(ROOT/path)==digest,path
    assert sha(original/'head_before_empty_fix.py')==protocol['inputs_and_sources_sha256'][(PACKAGE/'head.py').relative_to(ROOT).as_posix()]
    assert sha(original/'fit_script_before_verify_split.py')==protocol['inputs_and_sources_sha256'][Path(__file__).relative_to(ROOT).as_posix()]
    t=helpers();index,summary,people,reliability,_=t.load_data();trajectory=t.ref.runtime_modules()[2]
    mm=t.module('pose_deployment_original_model_verify',t.PACKAGE/'model.py')
    checkpoint=torch.load(original/'model.pt',map_location='cpu',weights_only=True)
    assert checkpoint['epoch']==80 and checkpoint['use_pose'] and checkpoint['held_out_family'] is None
    model=mm.PoseEventModel(use_pose=True).cpu().eval();model.load_state_dict(checkpoint['model_state_dict'],strict=True)
    norm=read(original/'normalization.json');asset=read(WEIGHTS);assert asset['normalization']==norm
    assert asset['provenance']['checkpoint_sha256']==sha(original/'model.pt')
    assert all(np.array_equal(np.asarray(asset['state_dict'][k],dtype=np.float32),v.numpy()) for k,v in checkpoint['model_state_dict'].items())
    save(run/'verification_receipt.json',dict(training_runs=0,checkpoint_sha256=sha(original/'model.pt'),head_asset_sha256=sha(WEIGHTS),
        original_failed_run='runs/pose_deployment_v001',change='Only empty batch fast return in new NumPy wrapper; verification function split for no-refit retry.',
        preserved_failed_source_hashes={n:sha(original/n) for n in ('head_before_empty_fix.py','fit_script_before_verify_split.py')},
        current_source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in (Path(__file__),PACKAGE/'head.py')}))
    verify(run,t,index,summary,people,reliability,trajectory,mm,model,norm,protocol,receipt)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--prepare',action='store_true');parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    if args.prepare:prepare();return
    run=EXP/'runs'/('pose_deployment_checks_v002' if args.verify_only else 'pose_deployment_v001');run.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter();status=dict(started_utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),command=sys.argv,exit_code=1,completed=False)
    try:
        verify_only(run) if args.verify_only else execute(run)
        status.update(completed=True,exit_code=0)
    except BaseException:status['error']=traceback.format_exc();print(status['error'],flush=True);raise
    finally:
        status.update(ended_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-started)
        save(run/'run_status.json',status);(run/'exit_code.txt').write_text(str(status['exit_code'])+'\n',encoding='ascii')

if __name__=='__main__':main()
