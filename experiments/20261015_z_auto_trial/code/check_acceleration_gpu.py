"""Fixed-CUDA old/new padding repair and every frozen z input, without GT."""
import argparse
import hashlib
import json
import sys
import types
from pathlib import Path


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def dump(p, x): p.write_bytes((json.dumps(x, indent=2)+'\n').encode())


def load(version, name):
    package = types.ModuleType(name)
    package.__path__ = [str(version/'participant/pingpang/participant/z_auto_v001')]
    sys.modules[name] = package
    return __import__(name+'.engine', fromlist=['Engine'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    a = ap.parse_args()
    assert not a.output.exists()
    import cv2
    import numpy as np
    import torch
    assert torch.__version__.split('+')[0]=='2.1.2', torch.__version__
    assert torch.cuda.is_available(), 'CUDA unavailable'
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    device = 'cuda:1' if torch.cuda.device_count()>1 else 'cuda:0'
    e = a.workspace/'experiments/20261015_z_auto_trial'
    modules = [load(e/'versions'/v, n) for v, n in [('v003', 'old_gpu_accel'), ('v004', 'new_gpu_accel')]]
    result = dict(status='running', torch=torch.__version__, device=device, cases=[], videos=[],
                  real_z_windows_per_arm=0, complete_video_inference=False, full_inference_FPS=None,
                  event_GT_read=False, extra_dependency_directory=False)
    try:
        torch.manual_seed(20261015)
        safe = [__import__(name+'.backend_compat', fromlist=['install']).install(types.SimpleNamespace(), torch)
                for name in ['old_gpu_accel', 'new_gpu_accel']]
        with torch.inference_mode():
            for dtype in ['none', 'bool', 'additive', 'finite_additive']:
                for padded in [False, True]:
                    q, k, v = [torch.randn(2, 2, 7, 8, device=device) for _ in range(3)]
                    mask = None
                    if dtype!='none':
                        vis = torch.ones((2, 7), dtype=torch.bool, device=device)
                        if padded: vis[0, 3:] = False; vis[1, 5:] = False
                        keep = vis[:, None, :, None] & vis[:, None, None, :]
                        mask = keep if dtype=='bool' else torch.where(keep, 0., -1e9 if dtype=='finite_additive' else -float('inf'))
                    old = safe[0](q, k, v, attn_mask=mask, dropout_p=0.)
                    new = safe[1](q, k, v, attn_mask=mask, dropout_p=0.)
                    assert torch.isfinite(old).all() and torch.isfinite(new).all()
                    assert torch.equal(old, new), (dtype, padded, (old-new).abs().max().item())
                    result['cases'].append(dict(mask=dtype, padded=padded, exactly_equal=True))
            models = [__import__(name+'.models', fromlist=['ZModel']).ZModel(device, 16)
                      for name in ['old_gpu_accel', 'new_gpu_accel']]
            for f in sorted((e/'runs/full_v002/Fusion/diagnostics').glob('*_events.json')):
                d = read(f)
                z = d['automatic_z']
                if z['reference_frame'] is None:
                    result['videos'].append(dict(video_id=f.stem.removesuffix('_events'), windows=0, exactly_equal=True))
                    continue
                table = next(r for r in z['reference_review'] if r['frame_id']==z['reference_frame'])
                regs = {r['frame_id']: np.asarray(r['H_source_to_reference']) for r in z['registration'] if r['status']=='accepted'}
                raw = {r['observed_frame_id']: r['detection'] for r in d['raw_detections'] if not r['center_is_padding']}
                windows = []
                for row in z['windows']:
                    if row['status']!='inferred': continue
                    ids = row['frames']
                    xy = [(regs[g]@np.array([raw[g]['x'], raw[g]['y'], 1.]))[:2] for g in ids]
                    windows.append(dict(xy=xy, times=np.asarray(ids)/z['actual_container_fps']))
                old, new = [model.predict(windows, table['keypoints_xy'], table['visibility'], 1920, 1080) for model in models]
                assert len(old)==len(new)==len(windows)
                assert all(np.array_equal(x, y) for x, y in zip(old, new)), f.name
                result['real_z_windows_per_arm'] += len(windows)
                result['videos'].append(dict(video_id=f.stem.removesuffix('_events'), windows=len(windows), exactly_equal=True))
        assert len(result['videos'])==15 and result['real_z_windows_per_arm']==1016
        result['status']='ok'
        print(json.dumps(dict(status='ok', device=device, windows_per_arm=1016, attention_cases=8)))
    except BaseException as ex:
        result.update(status='failed', error=f'{type(ex).__name__}: {ex}')
        raise
    finally:
        dump(a.output, result)


if __name__=='__main__': main()
