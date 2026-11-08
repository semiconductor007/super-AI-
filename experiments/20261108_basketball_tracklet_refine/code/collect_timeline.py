"""Extract the runtime sampler's exact features from saved D1+A rows, without GT."""
import argparse
import pathlib
import sys
import time

import av
import cv2
import numpy as np

from common import check_manifest, metrics, recorded_run, save, sha


def main(a):
    manifest = check_manifest(a.input, a.split)
    sys.path.insert(0, str(a.task.resolve()))
    from core.types import Track
    from participant.bb_reid_v1.embedder import Embedder
    from participant.bb_tracklet_refine_v1.sampling import TimelineBank

    cv2.setNumThreads(1)
    grouped = metrics.group(metrics.rows(a.predictions))
    weight = a.task / 'participant/weights/osnet_x0_25_basketball_v1.onnx'
    assert sha(weight) == 'dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02'
    frozen = {str(p): sha(p) for p in [a.input/'manifest.json', a.predictions, weight,
              pathlib.Path(__file__), a.task/'participant/bb_tracklet_refine_v1/sampling.py',
              a.task/'participant/bb_tracklet_link_v1/sampling.py']}
    save(a.output / 'protocol.json', {'hashes': frozen, 'split': a.split, 'GT_opened': False})
    embedder = Embedder(weight, threads=4)
    tracklets = {}
    timings = []
    for v in manifest['videos']:
        start = time.perf_counter()
        vid = v['video_id']
        bank = TimelineBank(vid, v['n_frames'])
        count = 0
        with av.open(str((a.input / v['path']).resolve())) as source:
            for f, frame in enumerate(source.decode(video=0)):
                rows = grouped[vid][f]
                if rows:
                    rgb = frame.to_ndarray(format='rgb24')
                    for row in rows:
                        bank.observe(rgb, Track(f, row['track_id'], tuple(row['bbox'])))
                count += 1
        assert count == v['n_frames']
        tracks, features = bank.extract(embedder)
        index = len(timings)
        tracklets[vid] = tracks
        np.save(a.output / f'features_{index}.npy', features, allow_pickle=False)
        timing = {'video_id': vid, 'frames': count, 'tracklets': len(tracks), 'samples': len(features),
                  'patch_bytes': bank.peak_patch_bytes, 'wall_sec': time.perf_counter() - start}
        timings.append(timing)
        print(timing, flush=True)
    save(a.output / 'tracklets.json', tracklets)
    assert all(sha(pathlib.Path(p)) == h for p, h in frozen.items())
    save(a.output / 'verification.json', {
        'frames': sum(r['frames'] for r in timings), 'samples': sum(r['samples'] for r in timings),
        'maximum_retained_patch_bytes': max(r['patch_bytes'] for r in timings), 'videos': timings,
        'files': {p.name: sha(p) for p in [a.output/'tracklets.json', *a.output.glob('features_*.npy')]},
        'full_inference_FPS_measured': False, 'GT_opened': False,
    })


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['task', 'input', 'predictions', 'output']:
        p.add_argument('--' + name, required=True, type=pathlib.Path)
    p.add_argument('--split', required=True, choices=['cal', 'dev'])
    a = p.parse_args()
    recorded_run(a.output, lambda: main(a))
