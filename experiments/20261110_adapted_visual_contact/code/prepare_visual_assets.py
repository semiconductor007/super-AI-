"""Freeze metadata for development121 visual-stem extraction; never read video pixels."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil

import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = 'experiments/20261109_contact_visual_evidence'
DATASET = 'experiments/20261108_channel_event_adaptation/runs/dataset_v002/dense'
FOUNDATION = 'experiments/20261102_research_foundation'
MODEL = 'experiments/20261110_adapted_visual_contact/versions/v001/participant/pingpang/participant/adapted_visual_v001/model.py'
WEIGHTS = 'experiments/20261108_visual_event_features/runs/pretrained_v001/mobilenet_v3_small-047dcff4.pth'
WEIGHTS_SHA = '047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f'
BUILDER_SHA = 'abe2a52b5e84aa87472ba672b7102fb66f7e182d3ac6fc43a9ae305590ddcf73'
SERVER_MEDIA = '/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/research_foundation/input/native121'
SERVER_WEIGHTS = '/mnt/storage/experiments/20261108_visual_event_features/server_batches/visual_v001/bundle/workspace/' + WEIGHTS


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def lines(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            result.update(block)
    return result.hexdigest()


def save(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def contained(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Asset path escapes workspace')
    return path


def inventory(root, path):
    return dict(path=path.resolve().relative_to(root.resolve()).as_posix(),
                sha256=digest(path), bytes=path.stat().st_size)


def validate_inputs(root, files):
    """Return input rows and unlabelled crop requests after frozen identity checks."""
    paths = {}
    for key, info in files.items():
        path = contained(root, info['path'])
        if digest(path) != info['sha256'] or path.stat().st_size != info['bytes']:
            raise ValueError('Frozen input changed: ' + key)
        paths[key] = path
    if files['builder']['sha256'] != BUILDER_SHA:
        raise ValueError('The reused RGB sampling helper differs')
    helper = module('adapted_original_rgb_sampling', paths['builder'])
    allow = read(paths['allowlist'])
    allowed = set(allow['video_ids'])
    clips = {c['clip_id']: c for c in read(paths['native_index'])['clips']}
    if allow['role'] != 'development' or len(allowed) != 121 or set(clips) != allowed:
        raise ValueError('Only the original development121 native index is allowed')
    original_receipt = read(paths['original_rgb_receipt'])
    for key in ('native_index', 'allowlist', 'candidate_index'):
        if files[key]['sha256'] != original_receipt[key + '_sha256']:
            raise ValueError('Source identity differs from the previous RGB receipt: ' + key)
    if files['candidate_index']['sha256'] != helper.CANDIDATES_SHA:
        raise ValueError('Frozen CHANNEL candidate index differs')
    original = lines(paths['candidate_index'])
    if {r['video_id'] for r in original} - allowed:
        raise ValueError('Candidate pool includes a video outside development121')
    candidates = sorted((r for r in original if r['view'] == 'augmented'), key=lambda r: r['row_index'])
    rows = lines(paths['rows'])
    temporal = np.load(paths['time_features'], allow_pickle=False)
    for name in ('rows.jsonl', 'time_features.npy'):
        key = 'rows' if name == 'rows.jsonl' else 'time_features'
        if files[key]['sha256'] != original_receipt['files'][name]['sha256']:
            raise ValueError('Original row/time metadata must be preserved byte-for-byte')
    if len(rows) != 17559 or len(rows) != len(candidates) or temporal.shape != (len(rows), 3, 2):
        raise ValueError('Unexpected augmented candidate or temporal array shape')
    if temporal.dtype != np.float32 or not np.isfinite(temporal).all():
        raise ValueError('Unexpected temporal dtype or values')
    keys = ('row_index', 'candidate_id', 'physical_candidate_id', 'video_id', 'native_frame', 'native_pts_seconds')
    requests = defaultdict(lambda: defaultdict(list))
    for index, (row, candidate) in enumerate(zip(rows, candidates)):
        if row['array_index'] != index or any(row[k] != candidate[k] for k in keys):
            raise ValueError('Original row mapping differs')
        clip = clips[row['video_id']]
        pts, center = clip['pts_seconds'], row['native_frame']
        width, height = clip['width'], clip['height']
        x, y = (candidate['center_observation'][key] for key in ('x', 'y'))
        if ((candidate['width'], candidate['height']) != (width, height) or
                not 0 <= center < len(pts) or abs(pts[center] - row['native_pts_seconds']) > helper.EPS or
                not (math.isfinite(x) and math.isfinite(y) and 0 <= x < width and 0 <= y < height)):
            raise ValueError('Candidate center differs: ' + row['candidate_id'])
        frame_ids = helper.frame_ids(pts, center)
        if row['frame_ids'] != frame_ids:
            raise ValueError('Original PTS-based frame selection differs')
        expected = np.zeros((3, 2), np.float32)
        for slot, frame in enumerate(frame_ids):
            if frame is not None:
                expected[slot] = (pts[frame] - pts[center], 1)
                requests[clip['clip_id']][frame].append((index, slot, x, y))
        if not np.array_equal(temporal[index], expected):
            raise ValueError('Original missingness or true relative time differs')
    if len({r['physical_candidate_id'] for r in rows}) != len(rows):
        raise ValueError('Repeated physical candidates')
    return paths, helper, clips, rows, temporal, requests


def prepare(output):
    if output.exists() or not output.is_relative_to(EXP / 'runs'):
        raise ValueError('Use a new directory under this experiment runs/')
    sources = dict(builder=ROOT / PREVIOUS / 'code/build_rgb_inputs.py',
        allowlist=ROOT / FOUNDATION / 'data/development_videos.json',
        native_index=ROOT / FOUNDATION / 'cache/native121/native_index.json',
        candidate_index=ROOT / DATASET / 'index.jsonl',
        original_rgb_receipt=ROOT / PREVIOUS / 'runs/rgb_inputs_v001/receipt.json',
        rows=ROOT / PREVIOUS / 'runs/rgb_inputs_v001/rows.jsonl',
        time_features=ROOT / PREVIOUS / 'runs/rgb_inputs_v001/time_features.npy')
    files = {key: inventory(ROOT, path) for key, path in sources.items()}
    _, _, clips, rows, temporal, requests = validate_inputs(ROOT, files)
    manifest = read(ROOT / DATASET / 'manifest.json')
    supervised = {name: inventory(ROOT, ROOT / DATASET / name)
                  for name in ('manifest.json', 'supervision.json', 'folds.json')}
    for name in ('supervision.json', 'folds.json'):
        if supervised[name]['sha256'] != manifest['output_sha256'][name]:
            raise ValueError('Original supervision/fold hash differs')
    split = read(ROOT / DATASET / 'folds.json')
    if set(split['video_groups']) != set(clips) or len(split['folds']) != 10:
        raise ValueError('Wrong source-fold membership')
    held_counts = Counter()
    for fold in split['folds']:
        train, held = set(fold['train_video_ids']), set(fold['held_out_video_ids'])
        if train & held or train | held != set(clips) or {split['video_groups'][v] for v in held} != {fold['held_out_family']}:
            raise ValueError('Invalid source-held-out fold')
        held_counts.update(held)
    if set(held_counts) != set(clips) or set(held_counts.values()) != {1}:
        raise ValueError('Each development video must be held out exactly once')
    supervision = read(ROOT / DATASET / 'supervision.json')
    indices = {r['row_index'] for r in rows}
    bags = [b for b in supervision['bags'] if b['view'] == 'augmented']
    if any(b['video_id'] not in clips or not set(b['indices']) <= indices for b in bags):
        raise ValueError('Supervised augmented event bag differs from image rows')
    if digest(ROOT / WEIGHTS) != WEIGHTS_SHA:
        raise ValueError('Original pretrained weights changed')
    output.mkdir(parents=True)
    for key in ('rows', 'time_features'):
        target = output / sources[key].name
        shutil.copyfile(sources[key], target)
        files[key] = inventory(ROOT, target)
    model_source = inventory(ROOT, ROOT / MODEL)
    plan = dict(schema='adapted_visual_assets.v1', created_utc=datetime.now(timezone.utc).isoformat(),
        files=files, supervised_files=supervised, model_source=model_source,
        extractor_source=inventory(ROOT, EXP / 'code/extract_stem_features.py'),
        prepare_source=inventory(ROOT, Path(__file__)),
        pretrained=dict(**inventory(ROOT, ROOT / WEIGHTS), server_path=SERVER_WEIGHTS,
            source='Torchvision MobileNet_V3_Small_Weights.IMAGENET1K_V1',
            server_path_verified_this_run=False), server_video_root=SERVER_MEDIA,
        server_path_verified_this_run=False,
        counts=dict(videos=len(clips), rows=len(rows), source_folds=10,
            event_bags=len(bags), event_bags_by_class=dict(Counter(str(b['class_id']) for b in bags)),
            backgrounds=sum(i in indices for i in supervision['background_indices']),
            native_frames=sum(c['frame_count'] for c in clips.values()),
            requested_distinct_frames=sum(len(v) for v in requests.values()),
            valid_slots_by_time=temporal[..., 1].sum(0).astype(int).tolist()),
        geometry=dict(output_pixels=96, physical_side='max(32, round(scale * height / 720))',
            scales_at_720=[80, 192], center='same fixed candidate x/y for all three times',
            boundary='same rounded top/left and zero padding as previous builder',
            resampling='PIL BILINEAR, replacing the previous 32px integer-bin area pooling',
            offsets_seconds=[-.08, 0., .08], maximum_time_error_seconds=.04,
            missing='zero stem with original explicit validity=0 and relative time=0'),
        encoder=dict(name='MobileNetV3-small.features[:10]', eval=True, trainable_parameters=0,
            batchnorm='frozen eval including affine parameters', classifier_forward=False,
            input_mean=[.485, .456, .406], input_std=[.229, .224, .225],
            output_shape=[len(rows), 3, 2, 96, 3, 3], dtype='float32',
            data_bytes=len(rows)*3*2*96*3*3*4, cache_return_required=False),
        scope=dict(development121_only=True, protected33_used=False, external130_used=False,
            public15_used=False, training_runs=0, video_decodes=0, model_forward_calls=0,
            full_rgb_cache_written=False, new_dependencies=False, ssh=False))
    save(output / 'plan.json', plan)
    receipt = dict(complete=True, plan=inventory(ROOT, output / 'plan.json'),
        counts=plan['counts'], pretrained=plan['pretrained'], encoder=plan['encoder'],
        local_torch='2.1.2+cpu', local_torchvision='0.16.2+cpu', local_numpy='1.26.4',
        local_training_python_has_pyav=False, note='No image extraction or training in this metadata preparation',
        payload_files=[*files.values(), *supervised.values(), model_source,
                       plan['extractor_source'], plan['prepare_source']], scope=plan['scope'])
    save(output / 'run_status.json', receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.output.resolve()), ensure_ascii=False))


if __name__ == '__main__':
    main()
