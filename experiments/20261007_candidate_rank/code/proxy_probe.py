"""Complete pose evidence for fixed internal clips; compare identical tracks."""
import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
BASE=ROOT/'experiments/20261007_tcn_controlled_trial'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);args=ap.parse_args()
    out=Path(args.output);out.mkdir(parents=True,exist_ok=False);started=now();timer=time.perf_counter()
    dump(out/'run_status.json',dict(status='running',started_at=started))
    try:
        plan=read(EXP/'run_plan.json')
        for rel,value in plan['proxy_input_hashes'].items():
            if sha(ROOT/rel)!=value:raise ValueError('Frozen proxy input changed: '+rel)
        import av,cv2,numpy as np,torch
        sys.path.insert(0,str(ROOT/'participant/pingpang'))
        sys.path.insert(0,str(ROOT/'experiments/20261007_team_event_pilot/code'))
        from participant.table_contact_v2.events import detect_events
        from participant.table_contact_v2.wrists import WristFilter
        from participant.contact_lazy_v3.scheduling import lazy_nms
        from participant.contact_rank_v4.ranking import rank_candidates
        from interval_events import score
        cfg=read(ROOT/'participant/pingpang/participant/configs/table_contact_v2.json')['pose']
        weight=ROOT/'participant/pingpang/participant'/cfg['path']
        if sha(weight)!=cfg['sha256']:raise ValueError('Pose weight mismatch')
        torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=True
        wrist=WristFilter(weight,'cuda:1' if torch.cuda.device_count()>1 else 'cuda:0',cfg)
        rows=read(BASE/'labels/reviewed_holdout.json')['clips'];metrics=[];query_counts=[]
        for row in rows:
            cid=row['clip_id'];cache=BASE/'runs/trial_v1_a0';v=read(cache/(cid+'.json'))
            if v['video_sha256']!=row['video_sha256'] or v['timestamps_seconds']!=row['timestamps_seconds']:raise ValueError('Clip alignment mismatch')
            old=read(cache/'diagnostics'/(cid+'_events.json'));d=old['diagnostics']
            track=v['track'];a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in track])
            candidates=[]
            def capture(items):candidates.extend(items);return items,{}
            detect_events(a,v['table_bounds'],'independent_wrists',capture)
            poses={int(k):value for k,value in d['candidate_filter']['poses'].items()}
            missing={p['frame_id'] for p in candidates}-poses.keys();frames={}
            video=(ROOT/v['actual_video_path']).resolve()
            if not video.is_relative_to(ROOT) or sha(video)!=v['video_sha256']:raise ValueError('Original video changed')
            with av.open(str(video)) as container:
                stream=container.streams.video[0];stream.thread_count=2
                for fid,f in enumerate(container.decode(stream)):
                    if fid in missing:
                        if f.pts is None or abs(float(f.pts*f.time_base)-row['timestamps_seconds'][fid])>1e-7:raise ValueError('Original pose PTS changed')
                        frames[fid]=cv2.resize(f.to_ndarray(format='rgb24'),(854,480))
            if set(frames)!=missing:raise ValueError('Missing candidate frame')
            poses.update(wrist.infer(frames))
            def infer(items):return {c['frame_id']:poses[c['frame_id']] for c in items}
            def classify(c,p):
                kept,evidence=wrist.filter_with_poses([c],p,(v['width'],v['height']))
                return bool(kept),evidence['evidence'][0]
            baseline,_=lazy_nms(candidates,infer,classify,4,6)
            if baseline!=old['events']:raise ValueError('Original proxy event replay changed '+cid)
            new,diag=rank_candidates(candidates,infer,classify,4,6)
            prediction={name:[dict(kind=1,frame=e['frame_id'],x=e['x'],y=e['y']) for e in events] for name,events in [('baseline',baseline),('candidate',new)]}
            scored={name:score(row,pred) for name,pred in prediction.items()}
            metrics.append(dict(clip_id=cid,split=row['split'],**scored))
            query_counts.append(dict(clip_id=cid,candidates=len(candidates),old_cached_pose_frames=len(poses)-len(missing),new_pose_frames=len(missing)))
            dump(out/(cid+'_ranking.json'),dict(predictions=prediction,ranking=diag,mixed_old_and_new_pose_cache=True))
        totals={}
        for split in ['development_proxy','confirmation_proxy']:
            totals[split]={}
            for name in ['baseline','candidate']:
                rs=[r[name]['classes']['1'] for r in metrics if r['split']==split]
                tp=sum(x['tp'] for x in rs);fp=sum(x['fp'] for x in rs);fn=sum(x['fn'] for x in rs)
                totals[split][name]=dict(tp=tp,fp=fp,fn=fn,f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
        dump(out/'metrics.json',dict(totals=totals,per_clip=metrics,query_counts=query_counts,
                                     independent_confirmation=False,official_score=False,full_fps_measured=False,
                                     scope='Repeated agent proxy regression; original detector cache plus missing model-selected pose frames; no GT pose sampling'))
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=started,finished_at=now(),elapsed_seconds=time.perf_counter()-timer,clips=len(rows),metrics_sha256=sha(out/'metrics.json')))
    except Exception as exc:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,started_at=started,finished_at=now(),error=repr(exc)));raise

if __name__=='__main__':main()
