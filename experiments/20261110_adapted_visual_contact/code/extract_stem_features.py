"""Stream native development121 crops through frozen MobileNet stem; no fitting."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import shutil
import sys
import time
import traceback

import numpy as np
from PIL import Image
import torch
from torchvision.models import mobilenet_v3_small

from prepare_visual_assets import (EXP, ROOT, WEIGHTS_SHA, contained, digest, inventory,
                                   module, read, save, validate_inputs)

OUTPUT_SIZE = 96
STEM_SHAPE = (96, 3, 3)
MEAN = (.485, .456, .406)
STD = (.229, .224, .225)


class FrozenStem(torch.nn.Module):
    def __init__(self, weights, device='cpu'):
        super().__init__()
        if digest(weights) != WEIGHTS_SHA:
            raise ValueError('Fixed ImageNet pretrained SHA256 differs')
        complete = mobilenet_v3_small(weights=None)
        complete.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True), strict=True)
        self.features = complete.features[:10]
        self.requires_grad_(False)
        self.register_buffer('mean', torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(STD).view(1, 3, 1, 1))
        self.to(device)
        self.train(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.inference_mode()
    def forward(self, rgb):
        if rgb.dtype != torch.uint8 or tuple(rgb.shape[1:]) != (3, 96, 96):
            raise ValueError('Expected N x 3 x 96 x 96 uint8 RGB')
        x = rgb.to(self.mean.device).float().div_(255.)
        result = self.features((x - self.mean) / self.std)
        if tuple(result.shape[1:]) != STEM_SHAPE or not torch.isfinite(result).all():
            raise ValueError('Invalid frozen stem shape/values')
        return result


def crop_rgb96(rgb, x, y, side):
    """Same physical crop/padding as the old helper, with explicit 96px bilinear resize."""
    height, width = rgb.shape[:2]
    left, top = round(x - side / 2), round(y - side / 2)
    right, bottom = left + side, top + side
    crop = rgb[max(top, 0):min(bottom, height), max(left, 0):min(right, width)]
    if crop.shape[:2] != (side, side):
        crop = np.pad(crop, ((max(-top, 0), max(bottom-height, 0)),
                            (max(-left, 0), max(right-width, 0)), (0, 0)))
    if crop.shape != (side, side, 3):
        raise ValueError('Unexpected physical crop extent')
    return np.asarray(Image.fromarray(crop).resize((96, 96), Image.Resampling.BILINEAR)).transpose(2, 0, 1)


def load_plan(root, plan_path, expected_sha):
    if digest(plan_path) != expected_sha:
        raise ValueError('Frozen plan SHA256 differs')
    plan = read(plan_path)
    if (plan['schema'] != 'adapted_visual_assets.v1' or plan['encoder']['dtype'] != 'float32' or
            plan['counts']['rows'] != 17559 or plan['counts']['videos'] != 121):
        raise ValueError('Unexpected extraction scope')
    for info in (plan['model_source'], plan['extractor_source'], plan['prepare_source']):
        if digest(contained(root, info['path'])) != info['sha256']:
            raise ValueError('Frozen implementation changed: ' + info['path'])
    loaded = validate_inputs(root, plan['files'])
    return plan, loaded


def check(weights, model_source, output, device):
    """Small random-input and synthetic crop checks, with no video/label reading."""
    if output.exists():
        raise FileExistsError('Choose a fresh check receipt')
    model_api = module('adapted_visual_interface_check', model_source)
    if tuple(model_api.STEM_SHAPE) != (3, 2, 96, 3, 3) or tuple(model_api.RGB_SHAPE) != (3, 2, 3, 96, 96):
        raise ValueError('Training/extraction shape contract differs')
    rng = np.random.default_rng(20261110)
    rgb = rng.integers(0, 256, (2, 3, 2, 3, 96, 96), dtype=np.uint8)
    stem = FrozenStem(weights, device)
    reference = model_api.ContactVisualModel(weights).to(device).eval()
    before = {k: v.detach().cpu().clone() for k, v in stem.state_dict().items()}
    stem.train(True)
    with torch.inference_mode():
        own = stem(torch.from_numpy(rgb.reshape(-1, 3, 96, 96))).reshape(2, 3, 2, 96, 3, 3)
        other = reference.extract_stem(torch.from_numpy(rgb).to(device))
        repeated = stem(torch.from_numpy(rgb.reshape(-1, 3, 96, 96))).reshape_as(own)
    if not torch.equal(own, other) or not torch.equal(own, repeated):
        raise ValueError('Standalone stem differs from training model or repeated forward')
    if any(p.requires_grad for p in stem.parameters()) or stem.training or any(
            not torch.equal(before[k], v.detach().cpu()) for k, v in stem.state_dict().items()):
        raise ValueError('Frozen stem state changed')
    synthetic = rng.integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    crop_checks = []
    for height, x, y in ((720, 620., 405.), (720, 0., 0.), (360, 639., 359.)):
        image = synthetic if height == 720 else synthetic[:360, :640]
        for scale in (80, 192):
            side = max(32, round(scale * height / 720))
            crop = crop_rgb96(image, x, y, side)
            assert crop.shape == (3, 96, 96) and crop.dtype == np.uint8
            crop_checks.append(dict(height=height, scale=scale, physical_side=side))
    output.parent.mkdir(parents=True, exist_ok=True)
    import torchvision
    receipt = dict(complete=True, check='random-only stem/shape/frozen-state/crop-interface',
        model_source_sha256=digest(model_source), extractor_source_sha256=digest(Path(__file__)),
        pretrained_sha256=digest(weights), synthetic_candidates=2, model_forward_calls=3,
        real_video_decodes=0, training_runs=0, exact_training_stem_match=True,
        frozen_state_unchanged=True, maximum_abs_difference=float((own-other).abs().max()),
        torch=torch.__version__, torchvision=torchvision.__version__, device=device,
        crop_checks=crop_checks, scope='No claims about real-video extraction or GPU compatibility')
    save(output, receipt)
    print(receipt, flush=True)


def extract(args):
    started = time.perf_counter()
    plan, loaded = load_plan(args.assets_root, args.plan, args.expected_plan_sha256)
    paths, helper, clips, rows, temporal, requests = loaded
    if torch.__version__.split('+')[0] != '2.1.2':
        raise ValueError('Use the existing fixed torch 2.1.2 environment')
    import torchvision
    if torchvision.__version__.split('+')[0] != '0.16.2':
        raise ValueError('Use the existing fixed torchvision 0.16.2 environment')
    if digest(args.weights) != plan['pretrained']['sha256'] or digest(args.weights) != WEIGHTS_SHA:
        raise ValueError('Pretrained identity differs')
    if args.output.exists():
        raise FileExistsError('Choose a fresh stem cache directory')
    args.output.mkdir(parents=True)
    status = dict(complete=False, started_utc=datetime.now(timezone.utc).isoformat(),
        stage='validated', plan_sha256=args.expected_plan_sha256, training_runs=0,
        public15_used=False, protected33_used=False, external130_used=False,
        full_rgb_cache_written=False, exit_code=None)
    save(args.output / 'run_status.json', status)
    if not args.execute:
        status.update(stage='plan_only', complete=True, exit_code=0)
        save(args.output / 'run_status.json', status)
        return
    try:
        import av
        stem = FrozenStem(args.weights, args.device)
        shape = (len(rows), 3, 2, *STEM_SHAPE)
        features = np.lib.format.open_memmap(args.output / 'stem_features.npy', mode='w+', dtype=np.float32, shape=shape)
        features[:] = 0
        encoded = np.zeros(shape[:3], dtype=bool)
        pending, destinations = [], []
        forward_calls = 0
        crop_digest = hashlib.sha256()

        def flush():
            nonlocal forward_calls
            if not pending:
                return
            pixels = np.stack(pending)
            crop_digest.update(pixels.tobytes())
            values = stem(torch.from_numpy(pixels)).cpu().numpy()
            for destination, value in zip(destinations, values):
                if encoded[destination]:
                    raise ValueError('A visual slot was extracted twice')
                features[destination] = value
                encoded[destination] = True
            forward_calls += 1
            pending.clear()
            destinations.clear()

        decoded_total, rgb_frames = 0, 0
        for video_number, clip in enumerate(clips.values(), 1):
            media = contained(args.video_root, clip['path'])
            if digest(media) != clip['media_sha256']:
                raise ValueError('Native media SHA256 differs: ' + clip['clip_id'])
            expected, decoded = clip['pts_seconds'], 0
            width, height = clip['width'], clip['height']
            sides = [max(helper.SIZE, round(scale * height / 720)) for scale in helper.SCALE_720]
            wanted = requests[clip['clip_id']]
            with av.open(str(media)) as container:
                stream = container.streams.video[0]
                stream.thread_type = 'FRAME'
                stream.codec_context.thread_count = 4
                for frame_index, frame in enumerate(container.decode(stream)):
                    decoded += 1
                    if (frame_index >= len(expected) or frame.pts is None or
                            abs(float(frame.pts * frame.time_base)-expected[frame_index]) > helper.EPS or
                            (frame.width, frame.height) != (width, height)):
                        raise ValueError(f'Native PTS/size differs: {clip["clip_id"]}:{frame_index}')
                    if frame_index not in wanted:
                        continue
                    rgb = frame.to_ndarray(format='rgb24')
                    rgb_frames += 1
                    for row, slot, x, y in wanted[frame_index]:
                        for scale, side in enumerate(sides):
                            pending.append(crop_rgb96(rgb, x, y, side))
                            destinations.append((row, slot, scale))
                            if len(pending) >= args.batch_size:
                                flush()
            if decoded != clip['frame_count']:
                raise ValueError('Decoded frame count differs: ' + clip['clip_id'])
            decoded_total += decoded
            status.update(stage='extracting', videos_completed=video_number, decoded_frames=decoded_total,
                          stem_forward_calls=forward_calls, wall_seconds=time.perf_counter()-started)
            save(args.output / 'run_status.json', status)
            if video_number % 10 == 0 or video_number == len(clips):
                print(f'{video_number}/{len(clips)} videos, {decoded_total} native frames', flush=True)
        flush()
        expected_mask = np.broadcast_to(temporal[:, :, 1:2].astype(bool), encoded.shape)
        if not np.array_equal(encoded, expected_mask):
            raise ValueError('Stem feature availability differs from the original time mask')
        features.flush()
        del features
        for key in ('rows', 'time_features'):
            shutil.copyfile(paths[key], args.output / paths[key].name)
        files = {name: dict(bytes=(args.output/name).stat().st_size, sha256=digest(args.output/name))
                 for name in ('stem_features.npy', 'rows.jsonl', 'time_features.npy')}
        receipt = dict(schema='adapted_visual_stem_cache.v1', complete=True, files=files,
            candidate_index_sha256=plan['files']['candidate_index']['sha256'],
            allowlist_sha256=plan['files']['allowlist']['sha256'],
            native_index_sha256=plan['files']['native_index']['sha256'],
            pretrained_sha256=WEIGHTS_SHA, model_source_sha256=plan['model_source']['sha256'],
            extractor_source_sha256=digest(Path(__file__)), plan_sha256=args.expected_plan_sha256,
            rows=len(rows), videos=len(clips), dtype='float32', stem_shape=list(shape),
            decoder=f'PyAV {av.__version__} CPU rgb24', torch=torch.__version__,
            torchvision=torchvision.__version__, pillow=Image.__version__, device=args.device,
            geometry=plan['geometry'], encoder=plan['encoder'], decoded_frames=decoded_total,
            requested_distinct_frames=rgb_frames, valid_slots_by_time=plan['counts']['valid_slots_by_time'],
            valid_crops=int(encoded.sum()), stem_forward_calls=forward_calls,
            streamed_rgb_sha256=crop_digest.hexdigest(), full_rgb_cache_written=False,
            frozen_parameters=True, batchnorm_eval=True, training_runs=0,
            protected33_used=False, external130_used=False, public15_used=False,
            wall_seconds=time.perf_counter()-started)
        save(args.output / 'receipt.json', receipt)
        status.update(complete=True, stage='complete', exit_code=0, receipt_sha256=digest(args.output/'receipt.json'),
                      wall_seconds=time.perf_counter()-started)
    except BaseException as error:
        status.update(stage='failed', exit_code=1, error=repr(error), traceback=traceback.format_exc(),
                      wall_seconds=time.perf_counter()-started)
        raise
    finally:
        save(args.output / 'run_status.json', status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assets-root', type=Path, default=ROOT)
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--expected-plan-sha256')
    parser.add_argument('--video-root', type=Path)
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--check-model', type=Path, help='Random-input interface check; no real video decoding')
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    if args.check_model:
        check(args.weights, args.check_model, args.output, args.device)
    else:
        if args.plan is None or args.expected_plan_sha256 is None or args.video_root is None or args.batch_size < 1:
            parser.error('--plan, --expected-plan-sha256, --video-root and a positive batch size are required')
        extract(args)


if __name__ == '__main__':
    main()
