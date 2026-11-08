"""Small local checks of time selection, actual ROI preprocessing and frozen BN."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
sys.path.insert(0, str(EXP/'versions/v001/participant/pingpang/participant'))
from local_visual_v001.sampling import nearest_slot, roi_xyxy
from local_visual_v001.encoder import FrozenVisualEncoder, preprocess_rois, WEIGHTS_URL, WEIGHTS_SHA256

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def main():
    started = time.perf_counter()
    output = EXP/'analysis/visual_preparation_check_v001.json'
    if output.exists(): raise FileExistsError(output)
    assert nearest_slot([.0,.04,.08],.02,0,.08)==0
    assert nearest_slot([.0,.04,.08],-.04,0,.08) is None
    assert nearest_slot([0,.04,.24,.28],.12,0,.28) is None
    assert nearest_slot([0,.04,.24,.28],.24,0,.28)==2
    assert nearest_slot([0,.04,.24,.28],.28,0,.28)==3
    assert nearest_slot([0,.04],.2,0,.3) is None
    assert nearest_slot([],0,0,1) is None
    assert roi_xyxy(1920,1080,0,0)==[0,0,432,432]
    assert roi_xyxy(1920,1080,1919,1079)==[1488,648,1920,1080]
    assert roi_xyxy(100,80,50,40)==[10,0,90,80]
    plan_path=EXP/'runs/plan_v001/plan.json'; plan=read(plan_path)
    rows=[json.loads(s) for s in (plan_path.parent/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
    with np.load(plan_path.parent/'slots.npz') as data:
        ids,mask=data['feature_indices'],data['mask']
        assert ids.shape==(17028,15) and mask[:,7].all()
        assert np.array_equal(ids[:,7],np.arange(17028))
        vid=np.array([r['video_index'] for r in rows])
        assert np.all(vid[np.maximum(ids,0)][mask]==np.broadcast_to(vid[:,None],ids.shape)[mask])
        assert np.all(np.abs(data['target_error_seconds'][mask])<=.0600001)
    video=plan['videos'][0]
    media=ROOT/'experiments/20261102_research_foundation/cache/native121'/video['path']
    assert sha(media)==video['media_sha256']
    wanted={rows[i]['native_frame']:rows[i] for i in video['feature_row_indices'][:2]}
    capture=cv2.VideoCapture(str(media)); images=[]; seals=[]
    try:
        for frame_id in range(max(wanted)+1):
            ok,bgr=capture.read(); assert ok
            if frame_id in wanted:
                row=wanted[frame_id]; rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                x1,y1,x2,y2=row['roi_xyxy']; crop=rgb[y1:y2,x1:x2].copy()
                images.append(crop); seals.append(dict(frame_id=frame_id,roi=row['roi_xyxy'],
                    crop_sha256=hashlib.sha256(crop.tobytes()).hexdigest()))
    finally: capture.release()
    torch.set_num_threads(2)
    weights=EXP/'runs/pretrained_v001/mobilenet_v3_small-047dcff4.pth'
    model=FrozenVisualEncoder(weights)
    tensor=preprocess_rois(images)
    before={n:v.clone() for n,v in model.named_buffers()}
    first=model(tensor);model.train(True);second=model(tensor)
    assert first.shape==(2,576) and torch.isfinite(first).all() and torch.equal(first,second)
    assert not any(m.training for m in model.modules()) and not any(p.requires_grad for p in model.parameters())
    assert all(torch.equal(before[n],v) for n,v in model.named_buffers())
    report=dict(completed=True,finished_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_seconds=time.perf_counter()-started,plan_sha256=sha(plan_path),script_sha256=sha(__file__),
        checks=['earlier tie','out of video','large gap missing','real post-gap frame valid',
                'missing nearest support','empty frame inventory','ROI clamps','all center slots exact',
                'no cross-video context','slot error bounded','real ROI shape','frozen parameter and BN state'],
        candidate_count=17028,valid_slots=int(mask.sum()),videos_without_candidates=[v['video_id'] for v in plan['videos'] if not v['feature_row_indices']],
        local_smoke=dict(video_id=video['video_id'],frames=seals,model_calls=2,processed_images=4,
            unique_images=2,features_shape=list(first.shape),repeat_exact=True,
            rgb_decoder='OpenCV local check; full server extraction uses exact native PyAV PTS',
            complete_extraction_validated=False),
        model=dict(weights_sha256=sha(weights),weights_bytes=weights.stat().st_size,
            frozen_feature_parameters=sum(p.numel() for p in model.parameters()),trainable_parameters=0),
        training_runs=0,scoring_runs=0,ssh=False,protected33_used=False)
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    asset=dict(weights_url=WEIGHTS_URL,sha256=WEIGHTS_SHA256,bytes=weights.stat().st_size,
        path=str(weights.relative_to(ROOT)),source='Torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1',
        code_license_source='https://github.com/pytorch/vision/blob/v0.16.2/LICENSE',
        project_data_training=False)
    (EXP/'analysis/encoder_asset_v001.json').write_text(json.dumps(asset,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True))

if __name__=='__main__': main()
