"""Export a local research artifact and verify fixed masks in ORT1.18.1 CPU."""
import argparse
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path


def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n',encoding='utf8')


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),exit_code=None,scope='local ONNX export and CPU equivalence only',server_access=False,training_runs=0)
    dump(run/'run_status.json',state);log=[]
    try:
        import cv2
        import numpy as np
        import torch
        import onnx
        import onnxruntime as ort
        import segmentation_models_pytorch as smp
        from PIL import Image
        assert onnx.__version__=='1.16.2' and ort.__version__=='1.18.1'
        checkpoint=exp/'analysis/table_segmentation.ckpt';protocol=load(exp/'protocol.json');assert sha(checkpoint)==protocol['checkpoint_sha256']
        ckpt=torch.load(checkpoint,map_location='cpu',weights_only=True);hp=ckpt['hyper_parameters'];sd=ckpt['state_dict']
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model=smp.create_model(hp['arch'],encoder_name=hp['encoder_name'],encoder_weights=None,in_channels=3,classes=1)
                self.register_buffer('mean',torch.zeros_like(sd['mean']));self.register_buffer('std',torch.ones_like(sd['std']))
            def forward(self,x):return self.model((x-self.mean)/self.std).sigmoid()
        model=Model();model.load_state_dict(sd,strict=True);model.eval();torch.set_num_threads(4)
        exported=run/'table_surface.onnx'
        torch.onnx.export(model,torch.zeros(1,3,320,640),str(exported),opset_version=17,input_names=['rgb_0_255'],output_names=['surface_probability'],do_constant_folding=True)
        onnx.checker.check_model(onnx.load(str(exported)))
        opts=ort.SessionOptions();opts.intra_op_num_threads=4
        session=ort.InferenceSession(str(exported),sess_options=opts,providers=['CPUExecutionProvider'])
        previous=load(exp/'runs/fixed_images_v3/results.json');selections=load(a.data_root/'experiments/20261013_e06_v002_trial/analysis/training_selection.json')
        cases=[]
        for p in selections:
            image=Path(p['local_frame']);assert sha(image)==previous['inputs'][str(image)]
            rgb=np.asarray(Image.open(image).convert('RGB'));x=cv2.resize(rgb,(640,320)).transpose(2,0,1)[None].astype(np.float32)
            actual=session.run(None,{'rgb_0_255':x})[0][0,0]
            reference=np.load(exp/'runs/fixed_images_v3/author_uint8'/(p['video_id']+'_probability.npy'))
            diff=np.abs(actual-reference);flips=int(((actual>.8)!=(reference>.8)).sum())
            assert np.isfinite(actual).all() and float(diff.max())<=2e-4,(p['video_id'],float(diff.max()))
            cases.append(dict(video_id=p['video_id'],max_probability_absolute_error=float(diff.max()),mean_probability_absolute_error=float(diff.mean()),mask_pixel_flips=flips))
            log.append(json.dumps(cases[-1]))
        # Same fixed external frame12, using the original video rather than an overlay.
        video=a.data_root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4';assert sha(video)==previous['inputs'][str(video)]
        cap=cv2.VideoCapture(str(video))
        for f in range(13):ok,bgr=cap.read()
        cap.release();assert ok
        x=cv2.resize(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),(640,320)).transpose(2,0,1)[None].astype(np.float32)
        actual=session.run(None,{'rgb_0_255':x})[0][0,0]
        ref=np.load(exp/'runs/fixed_images_v3/author_uint8/external_half_scene_f12_probability.npy');diff=np.abs(actual-ref)
        assert float(diff.max())<=2e-4
        cases.append(dict(video_id='external_half_scene_f12',max_probability_absolute_error=float(diff.max()),mean_probability_absolute_error=float(diff.mean()),mask_pixel_flips=int(((actual>.8)!=(ref>.8)).sum())))
        report=dict(status='ok',onnx_sha256=sha(exported),onnx_bytes=exported.stat().st_size,opset=17,
                    torch=torch.__version__,onnx=onnx.__version__,onnxruntime=ort.__version__,providers=session.get_providers(),
                    input_name='rgb_0_255',input_shape=[1,3,320,640],input_range=[0,255],input_type='float32 RGB',
                    cases=cases,maximum_absolute_error=max(p['max_probability_absolute_error'] for p in cases),
                    total_mask_pixel_flips=sum(p['mask_pixel_flips'] for p in cases),tolerance=2e-4,
                    source_checkpoint_sha256=sha(checkpoint),licensed_competition_integration=False,
                    actual_server_GPU_compatibility=False,full_inference_fps=None)
        dump(run/'verification.json',report);state.update(status='ok',finished_at=now(),exit_code=0,images=len(cases))
        print(json.dumps({k:report[k] for k in ('onnx_sha256','onnx_bytes','maximum_absolute_error','total_mask_pixel_flips')}))
    except Exception as e:
        state.update(status='failed',finished_at=now(),exit_code=1,error=f'{type(e).__name__}: {e}');log.append(state['error']);raise
    finally:
        dump(run/'run_status.json',state);(run/'run.log').write_text('\n'.join(log)+'\n',encoding='utf8');(run/'exit_code.txt').write_text(str(state['exit_code'])+'\n',encoding='utf8')


if __name__=='__main__':main()
