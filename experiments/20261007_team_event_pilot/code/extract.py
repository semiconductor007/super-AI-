"""Extract real deployment-detector input. Annotation xy never enters the model."""
import argparse,json,os,sys,time
from pathlib import Path
EXP=Path(__file__).resolve().parents[1];ROOT=EXP.parents[1]
sys.path.insert(0,str(ROOT/'experiments/20261003_detector_event_alignment/code'))
from extract_tracks import decode_clip,sha,now,dump

def resolve_video(root,row,inventory_row):
    assert row['video_sha256']==inventory_row['video_sha256'],'Video identity differs from inventory'
    for relative in (inventory_row['video_path'],row['video_path']):
        path=(root/relative.replace('\\','/')).resolve()
        assert path.is_relative_to(root.resolve()),'Media path outside workspace'
        if path.exists():
            assert sha(path)==row['video_sha256'],'Existing video hash mismatch'
            return path
    raise FileNotFoundError(row['clip_id'])

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',default='detector_tracks_v1');args=p.parse_args()
    if not args.run.replace('_','').replace('-','').isalnum():raise ValueError('Run identifier only')
    out=EXP/'runs'/args.run;out.mkdir(parents=True,exist_ok=False)
    started=now();timer=time.perf_counter();done=[]
    dump(out/'run_status.json',dict(status='preflight',pid=os.getpid(),started_at=started,completed_clips=0))
    try:
        cfg=json.loads((EXP/'config.json').read_text(encoding='utf-8'))
        labels_path=EXP/cfg['label_path'];assert sha(labels_path)==cfg['label_sha256']
        rows=json.loads(labels_path.read_text(encoding='utf-8'))['clips']
        assert len(rows)==len(cfg['clip_ids']) and {r['clip_id'] for r in rows}==set(cfg['clip_ids'])
        invpath=ROOT/'experiments/20261003_event_pilot/analysis/dataset_inventory.json'
        assert sha(invpath)==cfg['inventory_sha256']
        inventory={r['clip_id']:r for r in json.loads(invpath.read_text(encoding='utf-8'))['clips']}
        videos={r['clip_id']:resolve_video(ROOT,r,inventory[r['clip_id']]) for r in rows}
        runtime=ROOT/'participant/pingpang/participant';weights=runtime/cfg['ball_path']
        assert weights.resolve().is_relative_to(runtime.resolve()) and sha(weights)==cfg['ball_sha256']
        import torch,cv2
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; extraction not started')
        torch.set_num_threads(4);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=True
        sys.path.insert(0,str(ROOT/'participant/pingpang'))
        from participant.blurball_runtime.inference import BlurBallPredictor,BlurBallStream
        model=BlurBallPredictor(weights,device='cuda:0',threshold=.7,amp=True)
        assert model.checkpoint_metadata.get('epoch')==8;model.warmup(4)
        for r in rows:
            meta=dict(r,decoded_frames=r['frames'])
            video=videos[r['clip_id']];row=decode_clip(video,meta,model,BlurBallStream)
            row['actual_video_path']=video.relative_to(ROOT).as_posix()
            path=out/(r['clip_id']+'.json');dump(path,row)
            done.append(dict(clip_id=r['clip_id'],path=path.name,sha256=sha(path),frames=len(row['track']),visible_frames=sum(f['visible'] for f in row['track'])))
            dump(out/'run_status.json',dict(status='running',pid=os.getpid(),started_at=started,completed_clips=len(done)))
            print(r['clip_id'],len(done),len(row['track']),flush=True)
        dump(out/'index.json',dict(ball_sha256=sha(weights),label_sha256=sha(labels_path),config_sha256=sha(EXP/'config.json'),clips=done))
        dump(out/'run_status.json',dict(status='ok',exit_code=0,started_at=started,finished_at=now(),completed_clips=len(done),frames=sum(r['frames'] for r in done),elapsed_seconds=time.perf_counter()-timer))
    except Exception as exc:
        dump(out/'run_status.json',dict(status='failed',exit_code=1,started_at=started,finished_at=now(),completed_clips=len(done),error=str(exc)));raise
if __name__=='__main__':main()
