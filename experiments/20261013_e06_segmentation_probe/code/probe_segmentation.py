"""Local compatibility probe. No third-party training code or contact GT used."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path
import time


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),exit_code=None,training_runs=0,server_access=False,
               execution_type='local_CPU_segmentation_image_probe',full_inference_fps=None)
    dump(run/'run_status.json',state);log=[]
    try:
        import cv2
        import numpy as np
        import torch
        import torchvision
        import segmentation_models_pytorch as smp
        import timm
        from PIL import Image,ImageDraw
        protocol=load(exp/'protocol.json');checkpoint=exp/'analysis/table_segmentation.ckpt'
        assert sha(checkpoint)==protocol['checkpoint_sha256']
        assert torch.__version__=='2.1.2+cpu' and torchvision.__version__=='0.16.2+cpu'
        assert np.__version__=='1.26.4' and smp.__version__=='0.3.3' and timm.__version__=='0.9.2'
        torch.set_num_threads(4)
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True)
        hp=ckpt['hyper_parameters'];sd=ckpt['state_dict']
        assert (hp['arch'],hp['encoder_name'],hp['in_channels'],hp['out_classes'])==('unetplusplus','timm-regnety_002',3,1)
        class InferenceTopology(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model=smp.create_model(hp['arch'],encoder_name=hp['encoder_name'],
                    encoder_weights=None,in_channels=hp['in_channels'],classes=hp['out_classes'])
                self.register_buffer('mean',torch.zeros_like(sd['mean']))
                self.register_buffer('std',torch.ones_like(sd['std']))
            def forward(self,x):return self.model((x-self.mean)/self.std)
        model=InferenceTopology();model.load_state_dict(sd,strict=True);model.eval()
        selections=load(a.data_root/'experiments/20261013_e06_v002_trial/analysis/training_selection.json')
        cases=[];inputs={};images=[]
        prior=load(a.data_root/'experiments/20261013_e06_v002_trial/runs/train_geometry_v1/geometry_results.json')
        hashes={p['input_path']:p['input_sha256'] for p in prior['cases']}
        for p in selections:
            path=Path(p['local_frame']);assert sha(path)==hashes[str(path)]
            images.append((p['video_id'],np.asarray(Image.open(path).convert('RGB'))))
            inputs[str(path)]=sha(path)
        # Previous fixed counterexample image is already rendered without
        # source-image edits? Read the original video frame, not its overlay.
        video=a.data_root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4'
        cap=cv2.VideoCapture(str(video));ok=False
        for f in range(13):ok,bgr=cap.read()
        cap.release();assert ok
        images.append(('external_half_scene_f12',cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)));inputs[str(video)]=sha(video)
        grids={arm:[] for arm in protocol['preprocessing_arms']};observed_inferences=0
        for name,rgb in images:
            h,w=rgb.shape[:2];resized=cv2.resize(rgb,(640,320),interpolation=cv2.INTER_LINEAR)
            for arm in protocol['preprocessing_arms']:
                tensor=torch.from_numpy(resized.copy()).permute(2,0,1)[None]
                if arm=='unit_range_diagnostic':tensor=tensor.float()/255.
                start=time.perf_counter()
                with torch.inference_mode():prob=model(tensor).sigmoid()[0,0].numpy()
                seconds=time.perf_counter()-start;observed_inferences+=1
                assert np.isfinite(prob).all()
                mask=(prob>.8).astype(np.uint8)
                target=run/arm;target.mkdir(exist_ok=True)
                np.save(target/(name+'_probability.npy'),prob)
                Image.fromarray(mask*255).save(target/(name+'_mask.png'))
                restored=cv2.resize(mask,(w,h),interpolation=cv2.INTER_NEAREST)
                over=rgb.copy();over[restored>0]=(over[restored>0].astype(float)*.55+np.array([0,220,200])*.45).astype(np.uint8)
                im=Image.fromarray(over).resize((640,360));header=Image.new('RGB',(640,32),'#202020')
                ImageDraw.Draw(header).text((8,7),name+' '+arm+' mask='+str(round(float(mask.mean()),4)),fill='white')
                card=Image.new('RGB',(640,392));card.paste(header);card.paste(im,(0,32));card.save(target/(name+'_overlay.png'));grids[arm].append(card)
                count,labels,stats,centroids=cv2.connectedComponentsWithStats(mask,8)
                comps=sorted(stats[1:,cv2.CC_STAT_AREA].tolist(),reverse=True)
                cases.append(dict(image_id=name,arm=arm,mask_pixels=int(mask.sum()),mask_fraction=float(mask.mean()),
                    connected_component_sizes=comps[:10],probability_min=float(prob.min()),probability_max=float(prob.max()),
                    forward_seconds=seconds,mask_sha256=sha(target/(name+'_mask.png'))))
                log.append(f'{name} {arm}: mask_fraction={mask.mean():.6f} forward={seconds:.3f}s')
        for arm,cards in grids.items():
            grid=Image.new('RGB',(1920,392*((len(cards)+2)//3)),'#202020')
            for i,card in enumerate(cards):grid.paste(card,(i%3*640,i//3*392))
            grid.save(run/arm/'overview.png')
        report=dict(checkpoint_sha256=sha(checkpoint),strict_load_success=True,
            torch=torch.__version__,torchvision=torchvision.__version__,numpy=np.__version__,smp=smp.__version__,timm=timm.__version__,
            hyper_parameters=hp,parameters=sum(p.numel() for p in model.parameters()),checkpoint_mean=model.mean.flatten().tolist(),checkpoint_std=model.std.flatten().tolist(),
            cases=cases,inputs=inputs,licence_cleared_for_competition=False,preprocessing_contract_confirmed=False,
            mask_GT_available=False,event_scoring=False,full_inference_fps=None)
        dump(run/'results.json',report)
        state.update(status='ok',finished_at=now(),exit_code=0,images=len(images),segmentation_forwards=observed_inferences,
                     strict_load_success=True,competition_adoption=False)
        print(json.dumps({k:report[k] for k in ('strict_load_success','torch','parameters','checkpoint_mean','checkpoint_std')}))
        print(json.dumps(cases))
    except Exception as e:
        state.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}');log.append(state['error']);raise
    finally:
        dump(run/'run_status.json',state)
        (run/'run.log').write_text('\n'.join(log)+'\n',encoding='utf8')
        (run/'exit_code.txt').write_text(str(state['exit_code'])+'\n',encoding='utf8')


if __name__=='__main__':main()
