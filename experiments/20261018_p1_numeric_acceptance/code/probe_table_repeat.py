"""Bounded GPU diagnostic: unchanged table model, two RGB frames, three repeats.

No P1 adapter or ZModel is loaded. This is neither a throughput benchmark nor
a change to the competition runtime. Run only after the official preflight.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import traceback


def sha(data):
    return hashlib.sha256(data).hexdigest()


def run(args, result):
    protocol=json.loads(args.protocol.read_text(encoding='utf-8'))
    assert protocol['repeats_per_frame'] == 3 and len(protocol['frames']) == 2
    for name, expected in protocol['runtime_source_sha256'].items():
        assert sha((args.pingpang_root/name).read_bytes()) == expected, name
    manifest_path=args.input_root/'manifest.json'
    assert sha(manifest_path.read_bytes()) == protocol['manifest_sha256']
    videos={v['video_id']:v for v in json.loads(manifest_path.read_text(encoding='utf-8'))['videos']}
    import cv2
    import numpy as np
    import torch
    assert torch.__version__ == '2.1.2+cu118', torch.__version__
    device=torch.device(args.device)
    assert device.type=='cuda' and torch.cuda.is_available()
    assert device.index is not None and torch.cuda.device_count()>device.index
    torch.set_num_threads(4)
    sys.path.insert(0,str(args.pingpang_root.resolve()))
    from participant.z_auto_v001.models import TableModel
    from participant.z_auto_v001.reference_decode import decode_reference
    from participant.z_auto_v001 import preprocess
    table=TableModel(args.device)
    original_prepare=preprocess.prepare_table_tensor
    input_hashes=[]

    def traced_prepare(*pos,**kw):
        tensor,scratch=original_prepare(*pos,**kw)
        input_hashes.append(sha(tensor.numpy().tobytes()))
        return tensor,scratch

    preprocess.prepare_table_tensor=traced_prepare
    result.update(torch_version=torch.__version__,device=args.device,
                  gpu_name=torch.cuda.get_device_name(device),
                  deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),
                  protocol_sha256=sha(args.protocol.read_bytes()),
                  p1_adapter_loaded=False,z_model_constructed=False,results=[])
    try:
        for case in protocol['frames']:
            video_path=args.input_root/videos[case['video_id']]['path']
            assert sha(video_path.read_bytes())==case['video_sha256']
            capture=cv2.VideoCapture(str(video_path))
            try:
                assert capture.isOpened()
                bgr=None
                for _ in range(case['frame_id']+1):
                    ok,bgr=capture.read()
                    assert ok
            finally:
                capture.release()
            rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
            baseline=None
            baseline_decoded=None
            hashes=[]
            case_result=dict(video_id=case['video_id'],frame_id=case['frame_id'],
                             decoded_rgb_sha256=sha(rgb.tobytes()),rgb_shape=list(rgb.shape),repeats=[])
            result['results'].append(case_result)
            for repeat in range(3):
                # _heat owns its normal no-grad/device/copy semantics and D2H sync.
                heat=table._heat(rgb)
                assert len(input_hashes)==1
                hashes.append(input_hashes.pop())
                decoded=decode_reference(heat,table.decode,rgb.shape[1],rgb.shape[0])
                values=heat.numpy()
                assert np.isfinite(values).all()
                if baseline is None:
                    baseline=values.copy()
                    baseline_decoded=decoded
                diff=np.abs(values-baseline)
                filename=f'{case["video_id"]}_f{case["frame_id"]}_r{repeat}.npz'
                np.savez_compressed(args.output.parent/filename,heat=values)
                payload=(args.output.parent/filename).read_bytes()
                point_diffs=[abs(u-v) for a,b in zip(baseline_decoded['keypoints_xy'],decoded['keypoints_xy'])
                             if a is not None and b is not None for u,v in zip(a,b)]
                case_result['repeats'].append(dict(repeat=repeat,input_tensor_sha256=hashes[-1],
                    heat_sha256=sha(values.tobytes()),heat_shape=list(values.shape),
                    different_heat_values=int(np.count_nonzero(diff)),max_heat_abs_difference=float(diff.max()),
                    max_decoded_coordinate_difference_px=max(point_diffs,default=0.0),
                    same_visibility=decoded['visibility']==baseline_decoded['visibility'],
                    same_geometry_decision=(decoded['geometry']['usable'],decoded['geometry']['reason'])==
                                           (baseline_decoded['geometry']['usable'],baseline_decoded['geometry']['reason']),
                    heat_archive=filename,heat_archive_sha256=sha(payload),decoded=decoded))
            assert len(set(hashes))==1, 'Model inputs differed across repeats'
            case_result['all_inputs_byte_identical']=True
    finally:
        preprocess.prepare_table_tensor=original_prepare
    result['unchanged_table_heat_variation_demonstrated']=any(
        r['different_heat_values']>0 for c in result['results'] for r in c['repeats'])
    result['interpretation']='This isolates repeated unchanged table-model output. It does not identify the first differing CUDA kernel, establish hidden-set safety, change any acceptance threshold or measure full FPS.'


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pingpang-root',type=Path,required=True)
    parser.add_argument('--input-root',type=Path,required=True)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--device',default='cuda:1')
    args=parser.parse_args()
    if args.output.parent.exists():raise FileExistsError(args.output.parent)
    args.output.parent.mkdir(parents=True)
    result=dict(status='running',started_at_utc=datetime.now(timezone.utc).isoformat())
    exit_code=0
    try:
        run(args,result)
        result['status']='completed_diagnostic'
    except BaseException:
        result['status']='failed'
        result['error']=traceback.format_exc()
        exit_code=1
    finally:
        result['finished_at_utc']=datetime.now(timezone.utc).isoformat()
        result['exit_code']=exit_code
        args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    sys.exit(exit_code)
