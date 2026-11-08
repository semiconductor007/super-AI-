"""Reuse the exact prior runtime sampler for a fixed dev comparison."""
import argparse
from collections import defaultdict
import pathlib
import sys

import av
import cv2
import numpy as np

from common import check_manifest, metrics, recorded_run, save, sha


def main(a):
    manifest = check_manifest(a.input, 'dev')
    sys.path.insert(0, str(a.task.resolve()))
    from core.types import Track
    from participant.bb_tracklet_link_v1.sampling import TrackletBank
    from participant.bb_reid_v1.embedder import Embedder
    cv2.setNumThreads(1)
    weights = a.task/'participant/weights/osnet_x0_25_basketball_v1.onnx'
    assert sha(weights) == 'dbc135bbac20ceb0053e2522cd5645bd2f23434da5a465a4b736b3c4c5b1ce02'
    sources = [a.input/'manifest.json', a.predictions, weights, pathlib.Path(__file__),
               a.task/'participant/bb_tracklet_link_v1/sampling.py']
    frozen = {str(p): sha(p) for p in sources}
    save(a.output/'protocol.json', {'hashes': frozen, 'GT_opened': False, 'scope': 'fixed dev',
                                  'sampler': 'original L2 TrackletBank'})
    embedder = Embedder(weights, threads=4)
    grouped = metrics.group(metrics.rows(a.predictions))
    all_tracks, features, frames = [], [], 0
    for v in manifest['videos']:
        vid = v['video_id']
        bank = TrackletBank(vid)
        count = 0
        with av.open(str((a.input/v['path']).resolve())) as source:
            for f, frame in enumerate(source.decode(video=0)):
                rows = grouped[vid][f]
                if rows:
                    rgb = frame.to_ndarray(format='rgb24')
                    for r in rows:
                        bank.observe(rgb, Track(f, r['track_id'], tuple(r['bbox'])))
                count += 1
        assert count == v['n_frames']
        frames += count
        tracks, x, _ = bank.extract(embedder)
        offset = len(features)
        for t in tracks:
            t['samples'] = [offset+i for i in t['samples']]
        all_tracks.extend(tracks)
        features.extend(x)
        print(vid, count, len(tracks), len(x), flush=True)
    np.savez_compressed(a.output/'features.npz', features=np.asarray(features, np.float32).reshape(-1,512))
    save(a.output/'tracklets.json', all_tracks)
    assert all(sha(pathlib.Path(p)) == h for p,h in frozen.items())
    save(a.output/'verification.json', {'decoded_frames': frames, 'tracklets': len(all_tracks), 'samples': len(features),
                                      'GT_opened': False, 'files': {name: sha(a.output/name)
                                      for name in ['tracklets.json','features.npz']}})


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['task','input','predictions','output']:
        p.add_argument('--'+name, type=pathlib.Path, required=True)
    a = p.parse_args()
    recorded_run(a.output, lambda: main(a))
