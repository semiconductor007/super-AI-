"""Second fixed structural ablation, selected using public development results."""
import json,sys,time
from pathlib import Path
import cv2,numpy as np,torch
ROOT=Path('/mnt/storage');EXP=ROOT/'experiments/20261002_contact_geometry'
DATA=ROOT/'participant/pingpang/public_data';OLD=ROOT/'experiments/20261002_table_roi/runs/full_roi/outputs'
sys.path.insert(0,str(ROOT/'participant/pingpang'))
sys.path.insert(0,str(EXP/'code'))
from participant.table_contact_v2.events import detect_events
from participant.table_contact_v2.wrists import WristFilter
from evaluate_cached import summarize
from score import load_events


def main():
    torch.set_num_threads(4);cv2.setNumThreads(1)
    output=EXP/'runs/cached_wrists';output.mkdir(parents=True,exist_ok=False)
    config=json.loads((ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').read_text())
    pose_meta=json.loads((EXP/'analysis/pose_weight.json').read_text())
    config['pose']=dict(path='weights/table_contact/keypoints_coco.pth',sha256=pose_meta['sha256'],
                        source_url=pose_meta['source_url'],batch_size=4,person_confidence=.9,
                        joint_score_relative_to_median=.5,minimum_forearm_pixels_at_480=8.,wrist_distance_over_forearm=.5)
    plan=dict(recorded_before_pose_evaluation=True,hypothesis='Visual inspection shows racket hits among residual false events; reject only reliable pose wrist proximity before NMS.',
              structural_ablation=2,baseline='independent_sides',parameters=config['pose'],public_gt_use='Development diagnosis and candidate selection; not held-out test.',parameter_grid_search=False,
              uncertain_pose='Retain candidate',training=False)
    (EXP/'pose_experiment_plan.json').write_text(json.dumps(plan,indent=2))
    (ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').write_text(json.dumps(config,indent=2))
    locator=WristFilter(ROOT/'participant/pingpang/participant'/config['pose']['path'],'cuda:1',config['pose'])
    videos=json.loads((DATA/'manifest.json').read_text())['videos'];by_id={v['video_id']:v for v in videos}
    gt=load_events(DATA/'gt_public.jsonl',by_id,ground_truth=True)
    records=[];diagnostics=[]
    for video in videos:
        vid=video['video_id'];raw=[json.loads(line) for line in (OLD/'diagnostics'/f'{vid}_track.jsonl').read_text().splitlines()]
        previous=json.loads((OLD/'diagnostics'/f'{vid}_events.json').read_text());bounds=previous['diagnostics']['table_bounds']
        a=np.asarray([[p['frame_id'],p['x'] if p['visible'] else np.nan,p['y'] if p['visible'] else np.nan,p['confidence']] for p in raw])
        original_size=[]
        def provider(ids):
            cap=cv2.VideoCapture(str(DATA/video['path']));original_size.extend([int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]);frames={}
            if ids:
                for i in range(max(ids)+1):
                    ok,frame=cap.read()
                    if not ok:raise RuntimeError(f'Decode {vid} frame{i} failed')
                    if i in ids:frames[i]=cv2.cvtColor(cv2.resize(frame,(854,480)),cv2.COLOR_BGR2RGB)
            cap.release();return frames
        def filter_candidates(candidates):
            frames=provider({c['frame_id'] for c in candidates});started=time.perf_counter()
            poses=locator.infer(frames)
            kept,d=locator.filter_with_poses(candidates,poses,original_size)
            d.update(pose_seconds=time.perf_counter()-started,pose_frames=len(frames),poses=poses)
            return kept,d
        events,d=detect_events(a,bounds,'independent_wrists',filter_candidates)
        records.extend(dict(video_id=vid,**{k:e[k] for k in ('frame_id','x','y')}) for e in events)
        diagnostics.append(dict(video_id=vid,**d));print(vid,d['candidate_filter']['rejected_near_wrist'],len(events),flush=True)
    path=output/'predictions.jsonl';path.write_text(''.join(json.dumps(e)+'\n' for e in records))
    (output/'diagnostics').mkdir(exist_ok=True)
    (output/'diagnostics/poses.json').write_text(json.dumps(diagnostics,indent=2))
    result=summarize(path,videos,gt);(output/'score_accuracy_only.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
