"""Capture frozen CHANNEL inputs with CPU ONNX and native PyAV RGB/PTS."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
FROZEN = ROOT / ('experiments/20261108_final_pair_confirmation33/runs/packet_v001/'
                 'bundle/versions/CHANNEL_TABLE/participant/pingpang')
CAPTURE = ROOT / 'experiments/20261109_channel_external_retrain/code/capture_solution.py'

# The Windows CPU environment has ORT and Torch, while PyAV is available in
# the other Python environment. Keep only one frame in transit at a time.
DECODE = '''
import json
from pathlib import Path
import sys

index, video_id, deps = sys.argv[1:]
if deps:
    sys.path.insert(0, deps)
import av

index = Path(index)
clip, = (row for row in json.loads(index.read_text(encoding="utf-8-sig"))["clips"]
         if row["clip_id"] == video_id)
pts = clip["pts_seconds"]
count = 0
with av.open(str(index.parent / clip["path"])) as container:
    for frame in container.decode(container.streams.video[0]):
        if (count >= len(pts) or frame.is_corrupt or frame.pts is None or frame.time_base is None
                or abs(float(frame.pts * frame.time_base) - pts[count]) > 1e-8
                or (frame.width, frame.height) != (clip["width"], clip["height"])):
            raise ValueError(f"{video_id}: invalid native RGB/PTS at frame {count}")
        sys.stdout.buffer.write(frame.to_ndarray(format="rgb24").tobytes())
        count += 1
if count != len(pts):
    raise ValueError(f"{video_id}: decoded {count} frames, expected {len(pts)}")
'''


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def capture_type():
    sys.path.insert(0, str(FROZEN))
    spec = importlib.util.spec_from_file_location('participant.channel_local_capture', CAPTURE)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded.Solution


def run_clip(solution, meta, clip, args):
    pts = clip['pts_seconds']
    frame_size = meta.height * meta.width * 3
    solution.reset(meta)
    cmd = [str(args.decode_python), '-B', '-c', DECODE, str(args.index), meta.video_id,
           str(args.pyav_deps.resolve()) if args.pyav_deps else '']
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as decoder:
        try:
            for fid, value in enumerate(pts):
                raw = decoder.stdout.read(frame_size)
                if len(raw) != frame_size:
                    raise ValueError(f'{meta.video_id}: truncated RGB at frame {fid}')
                image = np.frombuffer(raw, dtype=np.uint8).reshape(meta.height, meta.width, 3)
                solution.process_frame(image, dict(video_id=meta.video_id, frame_id=fid,
                                                  pts=value, width=meta.width, height=meta.height))
            if decoder.stdout.read(1) or decoder.wait():
                raise ValueError(f'{meta.video_id}: decoder did not finish cleanly')
        finally:
            if decoder.poll() is None:
                decoder.kill()
    solution.finish_video(meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index', type=Path, required=True)
    parser.add_argument('--index-sha256', required=True)
    parser.add_argument('--allowlist', type=Path, required=True)
    parser.add_argument('--allowlist-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--only', help='Capture just this ID within the verified allowlist')
    parser.add_argument('--part', type=int, default=0)
    parser.add_argument('--parts', type=int, default=1)
    parser.add_argument('--decode-python', type=Path, required=True,
                        help='Explicit Python executable for the available PyAV build')
    parser.add_argument('--pyav-deps', type=Path)
    parser.add_argument('--ort-threads', type=int, default=4)
    args = parser.parse_args()
    args.index, args.output = args.index.resolve(), args.output.resolve()
    args.decode_python = args.decode_python.resolve(strict=True)
    if (sha(args.index) != args.index_sha256.lower()
            or sha(args.allowlist) != args.allowlist_sha256.lower()):
        raise ValueError('Native index or authorized membership changed')

    allow = read(args.allowlist)
    allowed = set(allow['video_ids'])
    clips = {clip['clip_id']: clip for clip in read(args.index)['clips']}
    manifest = args.index.with_name('manifest.json')
    metas = {row['video_id']: row for row in read(manifest)['videos']}
    if len(allowed) != allow['count'] or allowed != set(clips) or allowed != set(metas):
        raise ValueError('Native index and manifest must match the complete authorized membership')
    if not 0 <= args.part < args.parts <= len(allowed) or (args.only and args.parts != 1):
        parser.error('Invalid capture partition')
    ids = [args.only] if args.only else sorted(allowed)[args.part::args.parts]
    if set(ids) - allowed:
        raise ValueError('Requested clip outside the authorized membership')

    started = time.perf_counter()
    args.output.mkdir(parents=True, exist_ok=False)
    os.environ['PINGPANG_BACKEND'] = 'ort_cpu'
    os.environ['PINGPANG_ORT_THREADS'] = str(args.ort_threads)
    os.environ['PINGPANG_BALL_ONNX'] = str(FROZEN / 'participant/weights/ball.onnx')
    solution = capture_type()()
    from core.types import RunContext, VideoMeta
    import onnxruntime as ort
    context = RunContext(input_dir=str(args.index.parent), output_dir=str(args.output), decoder='cpu')
    solution.prepare(context)

    receipts = []
    for vid in ids:
        meta, clip = VideoMeta.from_entry(metas[vid]), clips[vid]
        path = (args.index.parent / clip['path']).resolve()
        if (not path.is_relative_to(args.index.parent) or sha(path) != clip['media_sha256']
                or (meta.path, meta.width, meta.height, meta.n_frames) !=
                   (clip['path'], clip['width'], clip['height'], clip['frame_count'])
                or meta.n_frames != len(clip['pts_seconds'])):
            raise ValueError(f'{vid}: media or index metadata differs')
        clip_started = time.perf_counter()
        run_clip(solution, meta, clip, args)
        captured = args.output / 'captures' / (vid + '.json')
        receipt = dict(video_id=vid, frames=meta.n_frames, seconds=time.perf_counter()-clip_started,
                       capture_sha256=sha(captured))
        receipts.append(receipt)
        print(json.dumps(receipt), flush=True)

    result = dict(completed=True, command=sys.argv, role=allow['role'], backend=context.info['backend'],
                  onnxruntime=ort.__version__, ort_threads=args.ort_threads, decoder='PyAV RGB24 with native PTS',
                  capture_source_sha256=sha(CAPTURE), index_sha256=args.index_sha256.lower(),
                  allowlist_sha256=args.allowlist_sha256.lower(), manifest_sha256=sha(manifest),
                  videos=receipts, seconds=time.perf_counter()-started)
    (args.output / 'receipt.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
