"""Fixed structural ablation against current v2, with pose for all new candidates."""
import json,sys,time
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_sg_timefit'
DATA=ROOT/'participant/pingpang/public_data';OLD=ROOT/'experiments/20261002_contact_geometry/runs/full_candidate/outputs/pingpang'
sys.path.insert(0,str(ROOT/'participant/pingpang'));sys.path.insert(0,str(ROOT/'experiments/20261002_contact_geometry/code'))
from participant.trajectory_fit_v3.events import detect_events,smooth_y
from participant.table_contact_v2.events import detect_events as baseline_events
from participant.table_contact_v2.wrists import WristFilter
from evaluate_cached import summarize
from score import load_events


def main():
    # This file shares a historical module basename; import scoring helper explicitly.
    torch.set_num_threads(4);cv2.setNumThreads(1)
    EXP.mkdir(parents=True,exist_ok=True);(EXP/'analysis').mkdir(exist_ok=True);(EXP/'logs').mkdir(exist_ok=True)
    out=EXP/'runs/cached_sg5';out.mkdir(parents=True,exist_ok=False);(out/'diagnostics').mkdir()
    config=json.loads((ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').read_text())
    plan=dict(hypothesis='Fixed five-frame degree2 y smoothing may reduce false impulses; retain actual times and original output xy/fid.',baseline='v2 independent_wrists, 81.26605718861566 local public-development total',window_frames=5,polynomial_degree=2,min_original_support=4,insufficient_support='raw',parameters_swept=False,weights_changed=False,training=False,public_gt_use='Development structural selection, not held-out',source_document='算法改进路线与团队协同方案.md',modules='participant.trajectory_fit_v3.events',selection_rule='Require overall improvement and no >0.01 absolute F1 loss in any angle; otherwise reject and retain v2.')
    (EXP/'experiment_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    pose=WristFilter(ROOT/'participant/pingpang/participant'/config['pose']['path'],'cuda:1',config['pose'])
    videos=json.loads((DATA/'manifest.json').read_text())['videos'];gt=load_events(DATA/'gt_public.jsonl',{v['video_id']:v for v in videos},ground_truth=True)
    records={k:[] for k in ('baseline','sg5')};diagnostics=[]
    for video in videos:
        vid=video['video_id'];raw=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        old=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text());d=old['diagnostics']
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        poses={int(k):r for k,r in d['candidate_filter']['poses'].items()};size=(video['width'],video['height'])
        initial=[]
        def capture(candidates):initial.extend(candidates);return candidates,{}
        detect_events(a,d['table_bounds'],candidate_filter=capture,post_mode='sg5')
        missing={c['frame_id'] for c in initial}-set(poses)
        started=time.perf_counter();frames={}
        if missing:
            cap=cv2.VideoCapture(str(DATA/video['path']))
            for i in range(max(missing)+1):
                ok,frame=cap.read()
                if not ok:raise RuntimeError(f'{vid}: decode frame{i}')
                if i in missing:frames[i]=cv2.cvtColor(cv2.resize(frame,(854,480)),cv2.COLOR_BGR2RGB)
            cap.release();poses.update(pose.infer(frames))
        def callback(candidates):
            assert {c['frame_id'] for c in candidates}<=set(poses)
            return pose.filter_with_poses(candidates,poses,size)
        baseline,_=baseline_events(a,d['table_bounds'],'independent_wrists',callback)
        replay,_=detect_events(a,d['table_bounds'],candidate_filter=callback,post_mode='none')
        assert replay==baseline==old['events'],vid
        sg,diag=detect_events(a,d['table_bounds'],candidate_filter=callback,post_mode='sg5')
        for name,events in [('baseline',baseline),('sg5',sg)]:records[name].extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
        diag.update(video_id=vid,new_pose_frames=len(missing),additional_decode_pose_seconds=time.perf_counter()-started)
        (out/'diagnostics'/f'{vid}.json').write_text(json.dumps(dict(poses=poses,diagnostics=diag),indent=2));diagnostics.append(dict(video_id=vid,baseline_events=len(baseline),sg_events=len(sg),new_pose_frames=len(missing)))
        print(vid,len(baseline),len(sg),len(missing),flush=True)
    result={}
    for name,events in records.items():
        path=out/f'{name}_predictions.jsonl';path.write_text(''.join(json.dumps(e)+'\n' for e in events))
        s=summarize(path,videos,gt);(out/f'{name}_score_accuracy_only.json').write_text(json.dumps(s,ensure_ascii=False,indent=2));result[name]=dict(accuracy=s['accuracy_out_of_75'],totals=s['totals'],per_angle=s['per_angle'])
    (EXP/'analysis/cached_sg_comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2));print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
