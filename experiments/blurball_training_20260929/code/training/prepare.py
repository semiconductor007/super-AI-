"""Create atomic RGB uint8 mmap caches without using any evaluation labels."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import cv2
import numpy as np

CACHE_VERSION = 1


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def read_ball_centers(annotation, actual_width, actual_height, decoded_frames):
    """Unlabelled/empty/multiple/invalid ball annotations remain masked."""
    label_width = int(annotation['frame_width'])
    label_height = int(annotation['frame_height'])
    if min(label_width, label_height) <= 0:
        raise ValueError('Invalid annotation coordinate dimensions')
    centers = np.zeros((decoded_frames, 2), dtype=np.float32)
    known = np.zeros(decoded_frames, dtype=np.bool_)
    counts = {'labelled': 0, 'missing': 0, 'ambiguous_or_invalid': 0, 'out_of_range_records': 0}
    seen = set()
    for record in annotation['frames']:
        fid = int(record['frame_id'])
        if fid in seen:
            raise ValueError('Duplicate annotation frame_id: ' + str(fid))
        seen.add(fid)
        if not 0 <= fid < decoded_frames:
            counts['out_of_range_records'] += 1
            continue
        boxes = [box for ann in record.get('annotations', []) if ann.get('label') == 'ball'
                 for box in ann.get('bbox_xyxy', [])]
        if len(boxes) != 1:
            if boxes:
                counts['ambiguous_or_invalid'] += 1
            continue
        box = np.asarray(boxes[0], dtype=np.float64)
        if (box.shape != (4,) or not np.isfinite(box).all()
                or box[2] <= box[0] or box[3] <= box[1]):
            counts['ambiguous_or_invalid'] += 1
            continue
        cx, cy = (box[:2] + box[2:]) / 2.0
        if not (0 <= cx < label_width and 0 <= cy < label_height):
            counts['ambiguous_or_invalid'] += 1
            continue
        centers[fid] = [cx * actual_width / label_width, cy * actual_height / label_height]
        known[fid] = True
    counts['labelled'] = int(known.sum())
    counts['missing'] = int(decoded_frames - known.sum())
    return centers, known, counts


def prepare_one(root, annotation_path, cache_dir):
    annotation_bytes = annotation_path.read_bytes()
    annotation = json.loads(annotation_bytes)
    video_path = root / annotation['video_path']
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    # Keep each source folder together; independent matches across folders are not assumed.
    group = annotation_path.parent.name
    video_id = str(annotation['video_id'])
    if '/' in video_id or '\\' in video_id or video_id in ('.', '..'):
        raise ValueError('Unsafe video_id')
    stem = group + '__' + video_id
    directory = cache_dir / 'clips' / stem
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / 'metadata.json'
    fingerprint = {'version': CACHE_VERSION, 'annotation_sha256': hashlib.sha256(annotation_bytes).hexdigest(),
                   'video_size': video_path.stat().st_size, 'video_mtime_ns': video_path.stat().st_mtime_ns}
    if metadata_path.is_file():
        old = json.loads(metadata_path.read_text())
        if old.get('fingerprint') == fingerprint and (directory/'rgb.npy').is_file() and (directory/'labels.npz').is_file():
            return old
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError('Cannot open video: ' + str(video_path))
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = float(cap.get(cv2.CAP_PROP_FPS))
    declared_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if min(actual_width, actual_height, declared_video_frames) <= 0:
        raise ValueError('Invalid video dimensions/frame count: ' + str(video_path))
    scale = 512.0 / max(actual_width, actual_height)
    affine = np.array([[scale, 0., 256.-scale*actual_width/2.],
                       [0., scale, 144.-scale*actual_height/2.]], dtype=np.float64)
    # Bound allocation by source metadata and validate decoded count explicitly.
    rgb_temp = directory / 'rgb.tmp.npy'
    cache = np.lib.format.open_memmap(rgb_temp, mode='w+', dtype=np.uint8,
                                     shape=(declared_video_frames, 288, 512, 3))
    n = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if n >= declared_video_frames:
            raise RuntimeError('Video decode exceeds declared frame count; refusing truncated cache')
        if bgr.shape[:2] != (actual_height, actual_width):
            raise ValueError('Video resolution changed midstream')
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        cache[n] = cv2.warpAffine(rgb, affine, (512, 288), flags=cv2.INTER_LINEAR)
        n += 1
    cap.release()
    cache.flush()
    del cache
    if n != declared_video_frames:
        raise RuntimeError(f'Video decoded {n}/{declared_video_frames} frames: {video_path}')
    centers_orig, known, counts = read_ball_centers(annotation, actual_width, actual_height, n)
    centers_model = np.c_[centers_orig, np.ones(n)] @ affine.T
    inside = (centers_model[:, 0] >= 0) & (centers_model[:, 0] < 512) & (centers_model[:, 1] >= 0) & (centers_model[:, 1] < 288)
    counts['outside_model_crop'] = int((known & ~inside).sum())
    known &= inside
    labels_temp = directory / 'labels.tmp.npz'
    np.savez(labels_temp, centers_model=centers_model.astype(np.float32), centers_orig=centers_orig,
             known=known, inverse_affine=cv2.invertAffineTransform(affine))
    os.replace(rgb_temp, directory/'rgb.npy')
    os.replace(labels_temp, directory/'labels.npz')
    metadata = {'cache_version': CACHE_VERSION, 'video_id': video_id, 'group': group,
                'relative_cache': str(directory.relative_to(cache_dir)), 'fingerprint': fingerprint,
                'source_annotation': str(annotation_path.resolve()), 'source_video': str(video_path.resolve()),
                'source_video_path': annotation['video_path'],
                'width': actual_width, 'height': actual_height, 'fps': video_fps, 'num_frames': n,
                'annotation_width': int(annotation['frame_width']), 'annotation_height': int(annotation['frame_height']),
                'annotation_num_frames': int(annotation['num_frames']),
                'coordinate_scale_x': actual_width / int(annotation['frame_width']),
                'coordinate_scale_y': actual_height / int(annotation['frame_height']),
                'labelled_frames': int(known.sum()), 'annotation_counts': counts}
    atomic_json(metadata_path, metadata)
    return metadata


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset-root', required=True)
    p.add_argument('--cache-dir', required=True)
    p.add_argument('--start', type=int, default=0, help='Sorted JSON list start index, inclusive')
    p.add_argument('--limit', type=int, help='Max videos prepared in this invocation')
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--shard-index', type=int, default=0)
    p.add_argument('--opencv-threads', type=int, default=2)
    args = p.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        p.error('Invalid shard selection')
    root = Path(args.dataset_root).resolve()
    cache_dir = Path(args.cache_dir).resolve()
    annotations = sorted((root/'annotations').rglob('*.json'))
    if not annotations:
        p.error('No training annotations under dataset-root/annotations')
    paths = annotations[args.start:None if args.limit is None else args.start+args.limit]
    paths = [path for i,path in enumerate(paths) if i % args.num_shards == args.shard_index]
    cv2.setNumThreads(args.opencv_threads)
    start = time.perf_counter()
    for i, path in enumerate(paths):
        metadata = prepare_one(root, path, cache_dir)
        print(json.dumps({'prepared': i+1, 'selected': len(paths), 'video_id': metadata['video_id'],
                          'frames': metadata['num_frames'], 'labelled': metadata['labelled_frames'],
                          'elapsed_seconds': time.perf_counter()-start}), flush=True)
    # Each shard writes its own manifest to avoid races. Train builds the complete
    # manifest from per-clip atomic metadata and verifies expected clip counts.
    atomic_json(cache_dir/f'prepare_shard_{args.shard_index}.json',
                {'dataset_root': str(root), 'expected_total_videos': len(annotations),
                 'selected_videos': len(paths), 'seconds': time.perf_counter()-start})


if __name__ == '__main__':
    main()
