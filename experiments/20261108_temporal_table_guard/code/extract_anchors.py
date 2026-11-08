"""Extract exact runtime temporal anchors from development121; CPU, no model/GT."""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
import sys
import time
import traceback

import cv2
from PIL import Image

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OUT = EXP / 'runs/anchors_v001'
PKG = EXP / 'versions/v001/participant/pingpang'
INDEX = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/videos.json'
MEDIA = ROOT / 'experiments/20261102_research_foundation/cache/native121'
WHITE = ROOT / 'experiments/20261102_research_foundation/data/development_videos.json'
FITS = ROOT / 'experiments/20261108_table_prior_potential/runs/server_full_runtime_v001/collection_20261107T184109911707Z/extracted/runs/table_training_v001/training/folds'
sys.path.insert(0, str(PKG))
from participant.table_guard_temporal_v001.sampling import TemporalSampler


def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, obj):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def extract(video, fold_id):
    started=time.perf_counter(); vid=video['clip_id']; source=MEDIA/video['path']
    assert sha(source)==video['media_sha256'], vid
    rows=[]
    def on_batch(samples):
        observations=[]
        for sample in samples:
            name=f"images/{vid}/{sample['frame_id']:06d}.png"; p=OUT/name
            p.parent.mkdir(parents=True,exist_ok=True)
            if p.exists(): raise ValueError('Duplicate actual anchor '+str(p))
            Image.fromarray(sample['rgb']).save(p,compress_level=1)
            compact={k:v for k,v in sample.items() if k!='rgb'}
            rows.append(dict(compact,image=name,image_sha256=sha(p)))
            observations.append(dict(compact,box=[],score=0.0))
        return observations, dict(forward_calls=0,image_count=0,tensor_preprocessing_seconds=0.,
            synchronized_forward_seconds=0.,prediction_to_cpu_seconds=0.)
    sampler=TemporalSampler(video['width'],video['height'],on_batch)
    cap=cv2.VideoCapture(str(source)); assert cap.isOpened(),vid
    try:
        for f,pts in enumerate(video['pts_seconds']):
            ok,bgr=cap.read(); assert ok,(vid,f)
            assert bgr.shape[:2]==(video['height'],video['width'])
            sampler.consume(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),f,pts)
        ok,_=cap.read(); assert not ok,vid
    finally: cap.release()
    receipt=sampler.finish()
    assert len(rows)==len({x['frame_id'] for x in rows})
    for r in rows: assert r['pts_seconds']==video['pts_seconds'][r['frame_id']]
    return dict(video_id=vid,fold_id=fold_id,width=video['width'],height=video['height'],
        frame_count=video['frame_count'],media_path=video['path'],media_sha256=video['media_sha256'],
        anchors=rows,segments=sampler.segments,sampling=receipt,
        seconds=time.perf_counter()-started)


def main():
    OUT.mkdir(parents=True,exist_ok=False); start=time.perf_counter()
    state=dict(completed=False,exit_code=1,started_utc=datetime.now(timezone.utc).isoformat(),
        model_forwards=0,training_runs=0,scoring_runs=0,protected33_used=False)
    try:
        allowed=set(read(WHITE)['video_ids']); videos=read(INDEX)['clips']
        assert len(allowed)==121 and {v['clip_id'] for v in videos}==allowed
        fold_of={}; models=[]; inputs={str(p.relative_to(ROOT)):sha(p) for p in [INDEX,WHITE,EXP/'protocol_v001.json',Path(__file__)]}
        for folder in sorted(FITS.iterdir()):
            membership=read(folder/'membership.json'); receipt=read(folder/'receipt.json')
            val=set(membership['validation_video_ids']); train=set(membership['train_video_ids'])
            assert not val&train and val|train==allowed
            for vid in val:
                assert vid not in fold_of; fold_of[vid]=folder.name
            model=folder/'model_final.pth'
            models.append(dict(fold_id=folder.name,path=str(model),sha256=sha(model),
                held_out_family=membership['held_out_family'],validation_video_ids=sorted(val)))
            inputs[str((folder/'membership.json').relative_to(ROOT))]=sha(folder/'membership.json')
            assert receipt['state']=='complete'
        assert set(fold_of)==allowed and len(models)==10
        cv2.setNumThreads(1)
        done=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(extract,v,fold_of[v['clip_id']]) for v in videos]
            for future in as_completed(futures):
                item=future.result();done.append(item)
                if len(done)%20==0: print(json.dumps(dict(completed_videos=len(done))),flush=True)
        manifest=dict(schema='temporal_table_anchors.v1',videos=sorted(done,key=lambda r:r['video_id']),
            fold_models=models,input_sha256=inputs,model_forwards=0,training_runs=0,protected33_used=False,
            image_encoding='losslessPNG RGB resized by actual runtime sampler; no independent preprocessing',
            video_count=len(done),anchor_count=sum(len(v['anchors']) for v in done))
        save(OUT/'temporal_anchors.json',manifest)
        state.update(completed=True,exit_code=0,video_count=121,anchor_count=manifest['anchor_count'])
        print(json.dumps({k:v for k,v in state.items() if k!='started_utc'}),flush=True)
    except Exception:
        state['error']=traceback.format_exc();raise
    finally:
        state.update(finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-start)
        save(OUT/'run_status.json',state);(OUT/'exit_code.txt').write_text(str(state['exit_code'])+'\n')


if __name__=='__main__':main()
