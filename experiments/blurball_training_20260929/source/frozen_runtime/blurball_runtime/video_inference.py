"""Usage: PYTHONPATH=parent python -m blurball_adapter.video_inference ..."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import cv2
import torch

from .inference import BlurBallPredictor, BlurBallStream


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--video', required=True)
    parser.add_argument('--weights', required=True)
    parser.add_argument('--output', required=True, help='Per-frame JSONL trajectory')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--step', type=int, default=3, choices=[1, 3])
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--threshold', type=float, default=None)
    parser.add_argument('--fp32', action='store_true')
    parser.add_argument('--start-frame-id', type=int, default=0)
    parser.add_argument('--max-frames', type=int, default=None)
    args = parser.parse_args()
    if args.max_frames is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    threshold = args.threshold if args.threshold is not None else (0.7 if args.step == 1 else 0.5)
    load_start = time.perf_counter()
    predictor = BlurBallPredictor(args.weights, args.device, threshold, not args.fp32)
    predictor.warmup(args.batch_size)
    load_seconds = time.perf_counter() - load_start
    stream = BlurBallStream(predictor, args.step, args.batch_size)
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise RuntimeError('Could not open video: ' + args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    declared_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # Timer includes decode, RGB conversion, preprocessing, GPU prediction,
    # postprocessing and flush. File serialization below is timed separately.
    start = time.perf_counter()
    frame_count = 0
    detections = []
    while args.max_frames is None or frame_count < args.max_frames:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        detections.extend(stream.push(rgb, args.start_frame_id + frame_count))
        frame_count += 1
    detections.extend(stream.finish())
    if predictor.device.type == 'cuda':
        torch.cuda.synchronize(predictor.device)
    elapsed = time.perf_counter() - start
    cap.release()
    expected_ids = list(range(args.start_frame_id, args.start_frame_id + frame_count))
    actual_ids = [item['frame_id'] for item in detections]
    if expected_ids != actual_ids:
        raise RuntimeError('Missing, duplicated or reordered frames')
    if frame_count == 0:
        raise RuntimeError('Video contains no decodable frames')
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8') as handle:
        for item in detections:
            handle.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
    metadata = {
        'video': str(Path(args.video).resolve()), 'weights': str(Path(args.weights).resolve()),
        'width': width, 'height': height, 'source_fps': fps,
        'declared_frames': declared_frames, 'decoded_frames': frame_count,
        'visible_frames': sum(item['visible'] for item in detections),
        'elapsed_seconds': elapsed, 'fps': frame_count / elapsed,
        'timer_scope': 'decode+RGB+preprocess+GPU+postprocess+flush; excludes load/warmup/JSON writing',
        'load_and_warmup_seconds': load_seconds,
        'step': args.step, 'batch_size': args.batch_size,
        'threshold': threshold, 'amp': predictor.amp,
        'device': str(predictor.device), 'torch': torch.__version__,
        'upstream_commit': '2f0f5496f7ba4b5b1a36790749935121b2ce972d',
        'checkpoint_metadata': predictor.checkpoint_metadata,
    }
    output.with_suffix('.metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
