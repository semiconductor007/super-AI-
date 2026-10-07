"""Exploratory A0-preserving ensemble proposal fusion, not independent validation."""
import argparse,hashlib,json,sys,time,os
from pathlib import Path
import numpy as np
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
BASE=ROOT/'experiments/20261007_tcn_controlled_trial'
sys.path.insert(0,str(BASE/'code'))
from common import check_sources,verified_inputs,now
sys.path.insert(0,str(ROOT/'experiments/20261007_team_event_pilot/code'))
from interval_events import score

def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8',newline='\n')

def candidates(prob,track,bounds,minimum=.1):
    if bounds is None:return []
    if prob.shape!=(len(track),3) or not np.isfinite(prob).all() or not np.allclose(prob.sum(1),1):raise ValueError('Invalid ensemble probabilities')
    result=[]
    for i,r in enumerate(track):
        p=float(prob[i,1])
        if p<minimum or not r['visible']:continue
        if i and prob[i-1,1]>=p:continue
        if i+1<len(prob) and prob[i+1,1]>p:continue
        if not(bounds[0]<=r['x']<=bounds[2] and bounds[1]<=r['y']<=bounds[3]):continue
        result.append(dict(kind=1,frame=i,confidence=p,x=float(r['x']),y=float(r['y'])))
    return result

def merge(base,extra,times,threshold,radius=.12):
    result=[dict(v) for v in base]
    for v in sorted(extra,key=lambda v:(-v['confidence'],v['frame'])):
        if v['confidence']<threshold:continue
        if any(abs(times[v['frame']]-times[b['frame']])<=radius+1e-9 for b in result if b['kind']==1):continue
        result.append(dict(v))
    return sorted(result,key=lambda v:v['frame'])

def aggregate(rows,pred):
    ledger=[score(r,pred[r['clip_id']]) for r in rows]
    d={k:sum(v['classes']['1'][k] for v in ledger) for k in ('tp','fp','fn')}
    denominator=2*d['tp']+d['fp']+d['fn'];d['f1']=2*d['tp']/denominator if denominator else None
    return dict(bounce=d,ledger=ledger)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--arm',required=True);ap.add_argument('--run',required=True);a=ap.parse_args()
    spec=read(EXP/'protocol.json')
    if a.arm not in spec['arms'] or not a.run.replace('_','').isalnum():raise ValueError('Unplanned arm/run')
    out=EXP/'runs'/a.run;out.mkdir(parents=True,exist_ok=False);start=time.perf_counter();started=now()
    def status(state,**more):dump(out/'run_status.json',dict(status=state,pid=os.getpid(),started_at=started,arm=a.arm,**more))
    status('preflight')
    try:
        if sha(BASE/'protocol.json')!=spec['base_protocol_sha256']:raise ValueError('Original protocol changed')
        check_sources();p,_,rows,_=verified_inputs();run=BASE/'runs/cpu_plain_v2_train';cache=BASE/'runs/trial_v1_a0'
        index=read(cache/'index.json');byid={r['clip_id']:r for r in index['clips']}
        if index['protocol_sha256']!=sha(BASE/'protocol.json') or index['source_lock_sha256']!=sha(BASE/'analysis/source_lock.json'):raise ValueError('A0 cache identity changed')
        probability=[];identity=[]
        for seed in spec['seeds']:
            dest=run/f'{a.arm}_seed{seed}';m=read(dest/'metrics.json')
            if m['arm']!=a.arm or m['seed']!=seed or m['trained_epochs']!=120 or m['provenance']['split_sha256']!=sha(BASE/'protocol.json'):raise ValueError('Wrong trained seed')
            if sha(dest/'best.pth')!=m['checkpoint_sha256']:raise ValueError('Checkpoint changed')
            probability.append(dict(np.load(dest/'probabilities.npz')))
            identity.append(dict(seed=seed,metrics_sha256=sha(dest/'metrics.json'),checkpoint_sha256=m['checkpoint_sha256'],probabilities_sha256=sha(dest/'probabilities.npz')))
        sys.path.insert(0,str(ROOT/'participant/pingpang'))
        from participant.table_contact_v2.wrists import WristFilter
        import av,cv2,torch
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable for frozen wrist evidence')
        torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=True
        participant=ROOT/'participant/pingpang/participant';config=read(participant/'configs/table_contact_v2.json')['pose'];weight=participant/config['path']
        if sha(weight)!=config['sha256']:raise ValueError('Frozen pose weight changed')
        wrists=WristFilter(weight,'cuda:1' if torch.cuda.device_count()>1 else 'cuda:0',config)
        dump(out/'identity.json',dict(protocol_sha256=sha(EXP/'protocol.json'),probe_source_sha256=sha(Path(__file__)),base_protocol_sha256=sha(BASE/'protocol.json'),base_source_lock_sha256=sha(BASE/'analysis/source_lock.json'),holdout_sha256=p['reviewed_holdout_sha256'],a0_cache_index_sha256=sha(cache/'index.json'),ensemble=identity,pose_config=config,confirmation_independent=False,production_ready=False))
        data={}
        for row in rows:
            cid=row['clip_id'];file=cache/byid[cid]['path']
            if sha(file)!=byid[cid]['sha256']:raise ValueError('A0 clip cache changed')
            v=read(file);prob=np.mean([pr[cid] for pr in probability],axis=0)
            if v['video_sha256']!=row['video_sha256'] or v['timestamps_seconds']!=row['timestamps_seconds']:raise ValueError('Clip alignment changed')
            cand=candidates(prob,v['track'],v['table_bounds'],spec['minimum_candidate_probability']);frames={};wanted={c['frame'] for c in cand}
            video=(ROOT/v['actual_video_path']).resolve()
            if not video.is_relative_to(ROOT) or sha(video)!=row['video_sha256']:raise ValueError('Media identity changed')
            with av.open(str(video)) as container:
                stream=container.streams.video[0];stream.thread_count=2
                for fid,f in enumerate(container.decode(stream)):
                    if fid in wanted:
                        if f.pts is None or abs(float(f.pts*f.time_base)-row['timestamps_seconds'][fid])>1e-7:raise ValueError('Pose original PTS mismatch')
                        frames[fid]=cv2.resize(f.to_ndarray(format='rgb24'),(854,480))
            if set(frames)!=wanted:raise ValueError('Missing proposal frame')
            poses=wrists.infer(frames)
            _,diagnostic=wrists.filter_with_poses([dict(frame_id=c['frame'],x=c['x'],y=c['y']) for c in cand],poses,(v['width'],v['height']))
            eligible=[]
            for c,d in zip(cand,diagnostic['evidence']):
                if d['nearest_wrist_distance_over_forearm'] is not None and not d['rejected']:eligible.append(c)
            data[cid]=dict(baseline=v['baseline_predictions'],eligible=eligible,times=v['timestamps_seconds'])
            dump(out/(cid+'_pose_evidence.json'),dict(clip_id=cid,candidates=cand,poses=poses,filter=diagnostic,eligible=eligible,annotations_not_used_for_pose_selection=True))
            status('running',completed_clips=len(data),total_clips=len(rows));print(cid,len(cand),len(eligible),flush=True)
        dev=[r for r in rows if r['split']=='development_proxy'];confirm=[r for r in rows if r['split']=='confirmation_proxy']
        def predict(items,threshold):return {r['clip_id']:merge(data[r['clip_id']]['baseline'],data[r['clip_id']]['eligible'],data[r['clip_id']]['times'],threshold,spec['merge_radius_seconds']) for r in items}
        sweep=[dict(threshold=t,metrics=aggregate(dev,predict(dev,t))) for t in spec['candidate_thresholds']]
        chosen=max(sweep,key=lambda r:(r['metrics']['bounce']['f1'] if r['metrics']['bounce']['f1'] is not None else -1,r['threshold']))
        threshold=chosen['threshold'];devpred=predict(dev,threshold);confpred=predict(confirm,threshold)
        result=dict(arm=a.arm,threshold=threshold,development=aggregate(dev,devpred),confirmation=aggregate(confirm,confpred),baseline_development=aggregate(dev,{r['clip_id']:data[r['clip_id']]['baseline'] for r in dev}),baseline_confirmation=aggregate(confirm,{r['clip_id']:data[r['clip_id']]['baseline'] for r in confirm}),confirmation_independent=False,production_ready=False,scope=spec['scope'],elapsed_seconds=time.perf_counter()-start)
        dump(out/'threshold_sweep.json',sweep);dump(out/'metrics.json',result);dump(out/'predictions.json',dict(development=devpred,confirmation=confpred));status('ok',exit_code=0,finished_at=now(),metrics_sha256=sha(out/'metrics.json'))
        print(json.dumps({k:result[k] for k in ['arm','threshold','elapsed_seconds']},ensure_ascii=False),flush=True)
    except Exception as exc:status('failed',exit_code=1,finished_at=now(),error=repr(exc));raise

if __name__=='__main__':main()
