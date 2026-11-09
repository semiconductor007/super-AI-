"""Extract native-time RGB crops aligned to the frozen CHANNEL dense candidates."""

import argparse
from bisect import bisect_left
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
DEVELOPMENT = ROOT / 'experiments/20261102_research_foundation'
NATIVE = DEVELOPMENT / 'cache/native121'
ALLOW = DEVELOPMENT / 'data/development_videos.json'
CANDIDATES = ROOT / 'experiments/20261108_channel_event_adaptation/runs/dataset_v002/dense/index.jsonl'
CANDIDATES_SHA = '942722a6090f4b259deee49a5c4ab8ca77cf18194cf123eddc6fd5c63fc50745'
OFFSETS = (-0.08, 0.0, 0.08)
MAX_TIME_ERROR = 0.04
SCALE_720 = (80, 192)
SIZE = 32
EPS = 1e-8


def digest(path):
    sha = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            sha.update(block)
    return sha.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def frame_ids(pts, center):
    """Pick one real frame on each side without crossing the clip boundary."""
    result = []
    for offset in OFFSETS:
        if offset == 0:
            result.append(center)
            continue
        target = pts[center] + offset
        if target < pts[0] - EPS or target > pts[-1] + EPS:
            result.append(None)
            continue
        lo, hi = (0, center) if offset < 0 else (center + 1, len(pts))
        index = bisect_left(pts, target, lo, hi)
        options = [i for i in (index - 1, index) if lo <= i < hi]
        selected = min(options, key=lambda i: (abs(pts[i] - target), i), default=None)
        if selected is not None and abs(pts[selected] - target) > MAX_TIME_ERROR + EPS:
            selected = None
        result.append(selected)
    return result


def crop_geometry(height):
    for scale in SCALE_720:
        side = max(SIZE, round(scale * height / 720))
        edges = np.arange(SIZE + 1) * side // SIZE
        widths = np.diff(edges).astype(np.uint32)
        yield side, edges[:-1], (widths[:, None] * widths[None, :])[:, :, None]


def crop_rgb(rgb, x, y, geometry):
    """Preserve the crop anchor and area-pool integer bins, padding edges with zero."""
    side, starts, area = geometry
    height, width = rgb.shape[:2]
    left, top = round(x - side / 2), round(y - side / 2)
    right, bottom = left + side, top + side
    crop = rgb[max(top, 0):min(bottom, height), max(left, 0):min(right, width)]
    if crop.shape[:2] != (side, side):
        crop = np.pad(crop, ((max(-top, 0), max(bottom - height, 0)),
                            (max(-left, 0), max(right - width, 0)), (0, 0)))
    col_sums = np.add.reduceat(crop, starts, axis=1, dtype=np.uint32)
    sums = np.add.reduceat(col_sums, starts, axis=0, dtype=np.uint32)
    return ((sums + area // 2) // area).astype(np.uint8).transpose(2, 0, 1)


def extract_clip(av, clip, requests, rgb_store, native_root=NATIVE):
    media = (native_root / clip['path']).resolve()
    if not media.is_relative_to(native_root.resolve()) or digest(media) != clip['media_sha256']:
        raise ValueError(f"Frozen media changed for {clip['clip_id']}")
    width, height = clip['width'], clip['height']
    expected = clip['pts_seconds']
    kernels = tuple(crop_geometry(height))
    decoded = 0
    with av.open(str(media)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'FRAME'
        stream.codec_context.thread_count = 4
        for index, frame in enumerate(container.decode(stream)):
            decoded += 1
            if (index >= len(expected) or frame.pts is None or
                    abs(float(frame.pts * frame.time_base) - expected[index]) > EPS or
                    (frame.width, frame.height) != (width, height)):
                raise ValueError(f"Native frame metadata changed for {clip['clip_id']}:{index}")
            if index not in requests:
                continue
            image = frame.to_ndarray(format='rgb24')
            for row, slot, x, y in requests[index]:
                for scale, geometry in enumerate(kernels):
                    rgb_store[row, slot, scale] = crop_rgb(image, x, y, geometry)
    if decoded != clip['frame_count']:
        raise ValueError(f"Wrong decoded frame count for {clip['clip_id']}")
    return decoded


def build(av, output):
    started = time.perf_counter()
    allow = read(ALLOW)
    allowed = set(allow['video_ids'])
    native_path = NATIVE / 'native_index.json'
    clips = {clip['clip_id']: clip for clip in read(native_path)['clips']}
    if len(allowed) != 121 or allowed != clips.keys() or allow['role'] != 'development':
        raise ValueError('The native index and the 121-video development allowlist differ')
    if digest(CANDIDATES) != CANDIDATES_SHA:
        raise ValueError('The frozen CHANNEL candidate index changed')
    with CANDIDATES.open(encoding='utf-8') as stream:
        candidates = [row for row in map(json.loads, stream) if row['view'] == 'augmented']
    candidates.sort(key=lambda row: row['row_index'])
    if (len({row['row_index'] for row in candidates}) != len(candidates) or
            not {row['video_id'] for row in candidates} <= allowed):
        raise ValueError('Unexpected candidate rows')

    count = len(candidates)
    output.mkdir(parents=True, exist_ok=False)
    rgb = np.lib.format.open_memmap(output / 'rgb.npy', mode='w+', dtype=np.uint8,
                                   shape=(count, 3, 2, 3, SIZE, SIZE))
    features = np.zeros((count, 3, 2), dtype=np.float32)
    requests = defaultdict(lambda: defaultdict(list))
    with (output / 'rows.jsonl').open('x', encoding='utf-8', newline='\n') as stream:
        for row, candidate in enumerate(candidates):
            clip = clips[candidate['video_id']]
            width, height = clip['width'], clip['height']
            pts, center = clip['pts_seconds'], candidate['native_frame']
            x, y = (candidate['center_observation'][k] for k in ('x', 'y'))
            if ((candidate['width'], candidate['height']) != (width, height) or
                    not 0 <= center < len(pts) or
                    abs(pts[center] - candidate['native_pts_seconds']) > EPS or
                    not (math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height)):
                raise ValueError(f"Candidate center differs for {candidate['candidate_id']}")
            ids = frame_ids(pts, center)
            for slot, index in enumerate(ids):
                if index is None:
                    rgb[row, slot] = 0
                else:
                    features[row, slot] = (pts[index] - pts[center], 1)
                    requests[clip['clip_id']][index].append((row, slot, x, y))
            metadata = {key: candidate[key] for key in ('row_index', 'candidate_id',
                'physical_candidate_id', 'video_id', 'native_frame', 'native_pts_seconds')}
            stream.write(json.dumps(dict(array_index=row, frame_ids=ids, **metadata),
                                    ensure_ascii=False, separators=(',', ':')) + '\n')
    np.save(output / 'time_features.npy', features, allow_pickle=False)

    decoded = 0
    for index, clip in enumerate(clips.values(), 1):
        decoded += extract_clip(av, clip, requests[clip['clip_id']], rgb)
        if index % 20 == 0 or index == len(clips):
            print(f'{index}/{len(clips)} videos, {decoded} native frames', flush=True)
    rgb.flush()
    del rgb
    receipt = dict(schema='channel_contact_rgb_inputs.v1', candidate_index_sha256=CANDIDATES_SHA,
        native_index_sha256=digest(native_path), allowlist_sha256=digest(ALLOW),
        implementation_sha256=digest(Path(__file__)), decoder=f'PyAV {av.__version__} CPU rgb24',
        rgb_order=['row', 'time', 'tight_context', 'RGB', 'height', 'width'],
        time_features=['relative_seconds', 'valid'], offsets_seconds=OFFSETS,
        maximum_time_error_seconds=MAX_TIME_ERROR, crop_sizes_at_720=SCALE_720,
        rows=count, videos=len(clips), decoded_frames=decoded,
        requested_distinct_frames=sum(map(len, requests.values())),
        valid_slots_by_time=features[..., 1].sum(axis=0).astype(int).tolist(),
        files={name: dict(bytes=(output / name).stat().st_size, sha256=digest(output / name))
               for name in ('rgb.npy', 'time_features.npy', 'rows.jsonl')},
        wall_seconds=time.perf_counter() - started)
    with (output / 'receipt.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pyav-deps', type=Path, help='Optional path to an existing PyAV installation')
    args = parser.parse_args()
    if args.pyav_deps:
        sys.path.insert(0, str(args.pyav_deps.resolve()))
    import av

    output = args.output.resolve()
    if not output.is_relative_to(EXP / 'runs'):
        parser.error('Output must be in the experiment runs directory')
    build(av, output)


if __name__ == '__main__':
    main()
