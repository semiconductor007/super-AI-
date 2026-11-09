"""Decode native RGB for a precomputed shortlist using the training crop contract."""
import argparse
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np

EXPERIMENTS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(EXPERIMENTS / '20261109_contact_visual_evidence/code'))
from build_rgb_inputs import extract_clip, frame_ids, read, SIZE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', required=True, type=Path)
    parser.add_argument('--requests', required=True, type=Path)
    parser.add_argument('--pyav-deps', required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.pyav_deps))
    import av

    clips = {c['clip_id']: c for c in read(args.index)['clips']}
    rows = read(args.requests)
    requests = defaultdict(lambda: defaultdict(list))
    times = np.zeros((len(rows), 3, 2), np.float32)
    rgb = np.lib.format.open_memmap(args.requests.parent / 'rgb.npy', mode='w+', dtype=np.uint8,
                                   shape=(len(rows), 3, 2, 3, SIZE, SIZE))
    for i, row in enumerate(rows):
        vid, center = row['video_id'], row['native_frame']
        clip = clips[vid]
        pts = clip['pts_seconds']
        for slot, index in enumerate(frame_ids(pts, center)):
            if index is None:
                rgb[i, slot] = 0
            else:
                times[i, slot] = pts[index] - pts[center], 1
                requests[vid][index].append((i, slot, row['x'], row['y']))
    for vid, by_frame in requests.items():
        extract_clip(av, clips[vid], by_frame, rgb, args.index.parent)
    rgb.flush()
    np.save(args.requests.parent / 'time_features.npy', times, allow_pickle=False)
    print(f'{len(rows)} shortlist candidates in {len(requests)} clips', flush=True)


if __name__ == '__main__':
    main()
