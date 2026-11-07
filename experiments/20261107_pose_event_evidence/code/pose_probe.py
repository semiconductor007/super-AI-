"""Offline COCO_V1 pose evidence at a sealed list of native candidate frames.

Diagnostic only: no event filtering, label reading, fitting, scoring, downloads
or runtime Solution. Heavy imports occur only inside the explicitly run probe.
Existing output directories are refused; failed runs retain partial evidence.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import contextlib
import hashlib
import inspect
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import re
import sys
import time
import traceback


EXPECTED_CANDIDATES = 263
EXPECTED_SMOKE = 10
FROZEN_WEIGHT_SHA256 = 'fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926'
PTS_EPSILON_SECONDS = 1e-9  # Floating representation only; not a matching tolerance.
KEYPOINT_NAMES = ('nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
                  'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
                  'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
                  'left_knee', 'right_knee', 'left_ankle', 'right_ankle')
# Explicit values of the torchvision v0.16.2 KeypointRCNN constructor defaults.
# min_size=None resolves internally to the listed six sizes (eval uses 800).
CONSTRUCTOR_DEFAULTS = dict(
    min_size=None, max_size=1333, image_mean=None, image_std=None,
    rpn_anchor_generator=None, rpn_head=None,
    rpn_pre_nms_top_n_train=2000, rpn_pre_nms_top_n_test=1000,
    rpn_post_nms_top_n_train=2000, rpn_post_nms_top_n_test=1000,
    rpn_nms_thresh=.7, rpn_fg_iou_thresh=.7, rpn_bg_iou_thresh=.3,
    rpn_batch_size_per_image=256, rpn_positive_fraction=.5, rpn_score_thresh=0.,
    box_roi_pool=None, box_head=None, box_predictor=None,
    box_score_thresh=.05, box_nms_thresh=.5, box_detections_per_img=100,
    box_fg_iou_thresh=.5, box_bg_iou_thresh=.5,
    box_batch_size_per_image=512, box_positive_fraction=.25, bbox_reg_weights=None,
    keypoint_roi_pool=None, keypoint_head=None, keypoint_predictor=None)
EXPECTED_EFFECTIVE_DEFAULTS = dict(
    min_size=[640, 672, 704, 736, 768, 800], max_size=1333,
    image_mean=[.485, .456, .406], image_std=[.229, .224, .225],
    rpn_pre_nms_top_n_test=1000, rpn_post_nms_top_n_test=1000,
    rpn_nms_thresh=.7, rpn_score_thresh=0.,
    box_score_thresh=.05, box_nms_thresh=.5, box_detections_per_img=100)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_torchvision_version(version):
    require(isinstance(version, str) and version.split('+')[0] == '0.16.2',
            'Runtime torchvision differs from audited v0.16.2 source; stop without package upgrades')


def validate_effective_defaults(effective):
    """Gate resolved internal defaults before any model forward is permitted."""
    require(isinstance(effective, dict), 'Effective model defaults must be a dictionary')
    for key, expected in EXPECTED_EFFECTIVE_DEFAULTS.items():
        require(key in effective and effective[key] == expected,
                f'Resolved model parameter differs from frozen protocol: {key}')


def finite(value):
    return isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)


def integer(value, minimum=0):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def valid_sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def checked_file(path, expected):
    require(valid_sha(expected), 'Expected SHA256 must be the complete lowercase digest')
    actual = sha256(path)
    require(actual == expected, f'SHA256 mismatch: {path}')
    return actual


def media_path(root, relative):
    require(isinstance(relative, str) and relative, 'Missing relative media path')
    normalized = PurePosixPath(relative.replace('\\', '/'))
    require(not normalized.is_absolute() and '..' not in normalized.parts and ':' not in relative,
            'Media path must be a contained relative path')
    root = Path(root).resolve()
    target = (root / Path(*normalized.parts)).resolve()
    require(target.is_relative_to(root), 'Resolved media path escapes workspace')
    return target


def native_media_path(native_root, video_id):
    require(isinstance(video_id, str) and re.fullmatch(r'[A-Za-z0-9_-]+', video_id), 'Unsafe video ID')
    root = Path(native_root).resolve()
    target = (root / 'videos' / (video_id + '.mp4')).resolve()
    require(target.is_relative_to(root), 'Resolved native media escapes package')
    return target


def validate_manifest(manifest, *, expected_count=EXPECTED_CANDIDATES, expected_smoke=EXPECTED_SMOKE, expected_videos=121):
    """Validate identity and admission before opening any media or weights."""
    require(isinstance(manifest, dict) and isinstance(manifest.get('schema'), str), 'Manifest schema missing')
    allowed, protected = manifest.get('allowed_video_ids'), manifest.get('protected_video_ids')
    require(isinstance(allowed, list) and isinstance(protected, list), 'Allowed/protected ID lists required')
    require(all(isinstance(v, str) for v in allowed + protected), 'Video IDs must be strings')
    require(len(set(allowed)) == len(allowed) and len(set(protected)) == len(protected), 'Duplicate policy IDs')
    require(not set(allowed) & set(protected), 'Allowed and protected IDs overlap')
    videos = manifest.get('videos')
    require(isinstance(videos, list), 'videos must be a list')
    require(len(videos) == expected_videos and len(allowed) == expected_videos, 'Expected complete admitted video scope')
    by_video = {}
    for video in videos:
        require(isinstance(video, dict), 'Invalid video entry')
        vid = video.get('video_id')
        require(vid in allowed and vid not in protected, 'Disallowed video ID')
        native_media_path('.', vid)
        require(vid not in by_video, 'Duplicate video entry')
        require(integer(video.get('frame_count'), 1), 'Invalid frame count')
        require(integer(video.get('width'), 1) and integer(video.get('height'), 1), 'Invalid image dimensions')
        require(valid_sha(video.get('media_sha256')), 'Full media SHA required')
        require(isinstance(video.get('camera_family'), str) and video['camera_family'], 'Missing camera family')
        # Pure path check only; no media access during schema admission.
        media_path('.', video.get('media_path'))
        pts = video.get('pts_seconds')
        require(isinstance(pts, list) and len(pts) == video['frame_count'], 'PTS count mismatch')
        require(all(finite(value) for value in pts), 'Missing or nonfinite native PTS')
        require(all(b > a for a, b in zip(pts, pts[1:])), 'Native PTS must be strictly increasing')
        by_video[vid] = video
    candidates = manifest.get('candidates')
    require(isinstance(candidates, list) and len(candidates) == expected_count,
            'Candidate count is not the frozen count')
    require(manifest.get('candidate_count') == expected_count, 'candidate_count header mismatch')
    by_id, identities = {}, set()
    for row in candidates:
        require(isinstance(row, dict), 'Invalid candidate row')
        vid = row.get('video_id')
        require(vid in by_video and vid in allowed and vid not in protected, 'Candidate video not admitted')
        video, frame = by_video[vid], row.get('native_frame_id')
        require(integer(frame) and frame < video['frame_count'], 'Native candidate frame out of range')
        cid = row.get('candidate_id')
        require(cid == f'{vid}:{frame}', 'Candidate identity does not match native frame')
        require(cid not in by_id and (vid, frame) not in identities, 'Duplicate candidate identity')
        require(row.get('raw_ball_input_frame_id') == frame + 1, 'Raw/native mapping is not exactly once')
        require(finite(row.get('pts_seconds')) and abs(row['pts_seconds'] - video['pts_seconds'][frame]) <= PTS_EPSILON_SECONDS,
                'Candidate native PTS mismatch')
        for key in ('media_path', 'media_sha256', 'width', 'height', 'camera_family'):
            require(key in row and row[key] == video.get(key), f'Candidate/video mismatch: {key}')
        require(valid_sha(row.get('rgb_sha256')), 'Full candidate RGB SHA required')
        ball = row.get('ball')
        require(isinstance(ball, dict) and all(finite(ball.get(key)) for key in ('x', 'y', 'conf')), 'Invalid ball observation')
        identities.add((vid, frame))
        by_id[cid] = row
    smoke, remaining = manifest.get('smoke_candidate_ids'), manifest.get('remaining_candidate_ids')
    require(isinstance(smoke, list) and len(smoke) == expected_smoke, 'Smoke count mismatch')
    require(isinstance(remaining, list) and len(remaining) == expected_count - expected_smoke, 'Remaining count mismatch')
    require(len(set(smoke + remaining)) == expected_count and set(smoke + remaining) == set(by_id),
            'Smoke/remaining must uniquely partition all candidates')
    # Frozen smoke selection is by hash within each camera family, not by pose quality.
    families = sorted({row['camera_family'] for row in candidates})
    require(len(families) == expected_smoke, 'Smoke requires one candidate per frozen camera family')
    chosen = [min((row for row in candidates if row['camera_family'] == family),
                  key=lambda row: (hashlib.sha256(row['candidate_id'].encode()).hexdigest(), row['candidate_id']))['candidate_id']
              for family in families]
    require(smoke == chosen, 'Smoke identities/order differ from frozen hash selection')
    return by_video, by_id


def validate_pose_output(raw, shapes=None):
    """Shape/finite admission only; zero detections and any finite scores pass."""
    require(isinstance(raw, dict), 'Model output must be a dictionary')
    required = ('boxes', 'labels', 'scores', 'keypoints', 'keypoints_scores')
    require(all(key in raw for key in required), 'Missing raw pose field')
    count = len(raw['boxes'])
    wanted = {'boxes': [count, 4], 'labels': [count], 'scores': [count],
              'keypoints': [count, 17, 3], 'keypoints_scores': [count, 17]}
    for key in required:
        require(isinstance(raw[key], list) and len(raw[key]) == count, f'Person count mismatch: {key}')
        if shapes is not None:
            require(shapes.get(key) == wanted[key], f'Tensor shape mismatch: {key}')
    require(all(isinstance(row, list) and len(row) == 4 for row in raw['boxes']), 'Box shape mismatch')
    require(all(integer(value) for value in raw['labels']), 'Labels must be integer class IDs')
    for points in raw['keypoints']:
        require(isinstance(points, list) and len(points) == 17, 'Expected 17 keypoints')
        require(all(isinstance(point, list) and len(point) == 3 for point in points), 'Expected x,y,v triplets')
    require(all(isinstance(row, list) and len(row) == 17 for row in raw['keypoints_scores']), 'Expected 17 raw keypoint scores')
    def all_finite(value):
        if isinstance(value, dict):
            return all(all_finite(v) for v in value.values())
        if isinstance(value, list):
            return all(all_finite(v) for v in value)
        return finite(value)
    require(all_finite(raw), 'Nonfinite or nonnumeric model output')
    return count


class InvocationLedger:
    def __init__(self, candidate_ids, claim_sink=None):
        self.allowed = set(candidate_ids)
        self.claimed, self.completed = set(), set()
        self.claim_sink = claim_sink

    def claim(self, candidate_id, phase):
        require(candidate_id in self.allowed and candidate_id not in self.claimed, 'Repeated or unplanned model invocation')
        self.claimed.add(candidate_id)
        if self.claim_sink:
            self.claim_sink(dict(candidate_id=candidate_id, phase=phase, state='claimed_before_model_call'))

    def complete(self, candidate_id):
        require(candidate_id in self.claimed and candidate_id not in self.completed, 'Invalid invocation completion')
        self.completed.add(candidate_id)


def process_phase(manifest, phase, decoder, infer, ledger, sink, metrics):
    """Injectable decode/infer core, exercised with synthetic frames only locally."""
    by_video = {video['video_id']: video for video in manifest['videos']}
    by_id = {row['candidate_id']: row for row in manifest['candidates']}
    ids = manifest['smoke_candidate_ids'] if phase == 'smoke' else manifest['remaining_candidate_ids']
    groups = OrderedDict()
    for cid in ids:
        row = by_id[cid]
        groups.setdefault(row['video_id'], {})[row['native_frame_id']] = row
    decode_receipts = []
    for vid, wanted in groups.items():
        video = by_video[vid]
        frames, count, previous = iter(decoder(video, set(wanted))), 0, None
        while True:
            prepared_at = time.perf_counter()
            try:
                frame = next(frames)
            except StopIteration:
                metrics['decode_seconds'] += time.perf_counter() - prepared_at
                metrics['prepare_seconds'] += time.perf_counter() - prepared_at
                break
            metrics['decode_seconds'] += time.perf_counter() - prepared_at
            require(count < video['frame_count'] and frame['frame_id'] == count, 'Continuous native decode identity mismatch')
            timestamp = frame['pts_seconds']
            require(finite(timestamp) and (previous is None or timestamp > previous), 'Invalid/nonincreasing decoded PTS')
            require(abs(timestamp - video['pts_seconds'][count]) <= PTS_EPSILON_SECONDS, 'Decoded source PTS mismatch')
            require(frame['width'] == video['width'] and frame['height'] == video['height'], 'Decoded dimensions mismatch')
            previous = timestamp
            candidate = wanted.get(count)
            count += 1
            metrics['decoded_frames'] += 1
            if candidate is None:
                metrics['prepare_seconds'] += time.perf_counter() - prepared_at
                continue
            rgb = frame['rgb']
            payload = rgb if isinstance(rgb, bytes) else rgb.tobytes(order='C')
            require(len(payload) == video['width'] * video['height'] * 3, 'RGB24 byte length mismatch')
            digest = hashlib.sha256(payload).hexdigest()
            require(digest == candidate['rgb_sha256'], 'Candidate RGB SHA mismatch')
            metrics['prepare_seconds'] += time.perf_counter() - prepared_at
            cid = candidate['candidate_id']
            ledger.claim(cid, phase)
            result = infer(rgb)
            person_count = validate_pose_output(result['raw'], result.get('shapes'))
            metrics['prepare_seconds'] += result.get('prepare_seconds', 0.0)
            metrics['model_call_seconds'] += result['model_call_seconds']
            metrics['output_seconds'] += result.get('output_prepare_seconds', 0.0)
            output_at = time.perf_counter()
            sink(dict(candidate_id=cid, video_id=vid, camera_family=candidate['camera_family'],
                      phase=phase, native_frame_id=candidate['native_frame_id'],
                      pts_seconds=timestamp, rgb_sha256=digest,
                      width=video['width'], height=video['height'], ball=candidate['ball'],
                      person_count=person_count, raw=result['raw'], tensor_shapes=result.get('shapes'),
                      model_call_seconds=result['model_call_seconds']))
            metrics['output_seconds'] += time.perf_counter() - output_at
            ledger.complete(cid)
        require(count == video['frame_count'], 'Decoded frame count differs from native manifest')
        require(all(row['candidate_id'] in ledger.completed for row in wanted.values()), 'Candidate missing after continuous decode')
        decode_receipts.append(dict(phase=phase, video_id=vid, decoded_frames=count,
                                    candidate_count=len(wanted), full_pts_verified=True))
    return decode_receipts


def prevalidate_inputs(manifest, decoder, metrics):
    """Complete all native/RGB checks before constructing or calling the model."""
    by_video = {video['video_id']: {} for video in manifest['videos']}
    for row in manifest['candidates']:
        by_video[row['video_id']][row['native_frame_id']] = row
    receipts, seen = [], set()
    for video in manifest['videos']:
        wanted = by_video[video['video_id']]
        frames, count, previous = iter(decoder(video, set(wanted))), 0, None
        while True:
            decode_at = time.perf_counter()
            try:
                frame = next(frames)
            except StopIteration:
                metrics['decode_seconds'] += time.perf_counter() - decode_at
                break
            metrics['decode_seconds'] += time.perf_counter() - decode_at
            require(count < video['frame_count'] and frame['frame_id'] == count, 'Precheck continuous native identity mismatch')
            timestamp = frame['pts_seconds']
            require(finite(timestamp) and (previous is None or timestamp > previous), 'Precheck invalid/nonincreasing PTS')
            require(abs(timestamp - video['pts_seconds'][count]) <= PTS_EPSILON_SECONDS, 'Precheck source PTS mismatch')
            require(frame['width'] == video['width'] and frame['height'] == video['height'], 'Precheck dimensions mismatch')
            previous = timestamp
            if count in wanted:
                rgb = frame['rgb']
                payload = rgb if isinstance(rgb, bytes) else rgb.tobytes(order='C')
                require(len(payload) == video['width'] * video['height'] * 3, 'Precheck RGB24 byte length mismatch')
                row = wanted[count]
                require(hashlib.sha256(payload).hexdigest() == row['rgb_sha256'], 'Precheck candidate RGB SHA mismatch')
                seen.add(row['candidate_id'])
            count += 1
            metrics['decoded_frames'] += 1
        require(count == video['frame_count'], 'Precheck native frame count mismatch')
        receipts.append(dict(video_id=video['video_id'], frame_count=count, rgb_candidates_verified=len(wanted)))
    require(seen == {row['candidate_id'] for row in manifest['candidates']}, 'Precheck did not verify all candidate images')
    return dict(passed=True, full_video_checks=receipts, candidates_rgb_verified=len(seen), model_calls=0)


def assemble_model(torch, resnet50, extractor, keypoint_constructor, frozen_bn,
                   overwrite_eps, weights_path, device):
    """Official COCO_V1 architecture without any implicit model download."""
    backbone = resnet50(weights=None, norm_layer=frozen_bn)
    backbone = extractor(backbone, 3)
    model = keypoint_constructor(backbone, num_classes=2, num_keypoints=17, **CONSTRUCTOR_DEFAULTS)
    state = torch.load(weights_path, map_location='cpu', weights_only=True)
    incompatibility = model.load_state_dict(state, strict=True)
    require(not incompatibility.missing_keys and not incompatibility.unexpected_keys, 'Strict state dictionary mismatch')
    overwrite_eps(model, 0.0)
    model.eval()
    model.to(device)
    return model


def peak_cpu_rss_bytes():
    if os.name == 'posix':
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(value if sys.platform == 'darwin' else value * 1024)
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage')]
        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        get_memory = ctypes.windll.psapi.GetProcessMemoryInfo
        get_memory.argtypes = (wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD)
        get_memory.restype = wintypes.BOOL
        require(get_memory(get_process(), ctypes.byref(counters), counters.cb),
                'Cannot read process peak RSS')
        return int(counters.PeakWorkingSetSize)
    return None


def dump_json(path, data):
    Path(path).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def jsonl_sink(stream):
    def write(row):
        stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    return write


def run_probe(args, output):
    started = time.perf_counter()
    status = dict(state='running', pid=os.getpid(), started_unix=time.time(),
                  diagnostic_only=True, candidate_count=EXPECTED_CANDIDATES, batch_size=1)
    metrics = dict(prepare_seconds=0.0, decode_seconds=0.0, model_call_seconds=0.0, output_seconds=0.0, decoded_frames=0)
    ledger, torch, device, startup_complete = None, None, None, False
    dump_json(output / 'run_status.json', status)
    try:
        checked_file(args.manifest, args.manifest_sha256)
        manifest = json.loads(Path(args.manifest).read_text(encoding='utf-8'))
        by_video, by_id = validate_manifest(manifest)
        require(args.weights_sha256 == FROZEN_WEIGHT_SHA256, 'Weights differ from frozen COCO_V1 protocol')
        weights_sha = checked_file(args.weights, args.weights_sha256)
        require(Path(args.weights).name == 'keypointrcnn_resnet50_fpn_coco-fc266e95.pth', 'Expected explicit COCO_V1 filename')
        media_checks = []
        for video in by_video.values():
            path = native_media_path(args.native_root, video['video_id'])
            checked_file(path, video['media_sha256'])
            media_checks.append(dict(video_id=video['video_id'], media_sha256=video['media_sha256'],
                                     original_manifest_media_path=video['media_path'], resolved_media_path=str(path)))
        import av
        import numpy as np
        def decoder(video, wanted):
            with av.open(str(native_media_path(args.native_root, video['video_id']))) as container:
                require(len(container.streams.video) == 1, 'Expected one video stream')
                for frame_id, frame in enumerate(container.decode(video=0)):
                    require(frame.pts is not None and frame.time_base is not None, 'Decoded frame lacks native PTS')
                    yield dict(frame_id=frame_id, pts_seconds=float(frame.pts * frame.time_base),
                               width=frame.width, height=frame.height,
                               rgb=frame.to_ndarray(format='rgb24') if frame_id in wanted else None)
        input_precheck = prevalidate_inputs(manifest, decoder, metrics)
        input_precheck.update(media_checks=media_checks, elapsed_before_model_seconds=time.perf_counter() - started,
                              av_version=av.__version__, av_library_versions=av.library_versions)
        dump_json(output / 'input_precheck.json', input_precheck)
        import torch
        import torchvision
        from torchvision.extension import _assert_has_ops
        from torchvision.models import resnet50
        from torchvision.models.detection import KeypointRCNN
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        from torchvision.models.detection._utils import overwrite_eps
        from torchvision.ops.misc import FrozenBatchNorm2d
        validate_torchvision_version(torchvision.__version__)
        require(torch.__version__.split('+')[0] == '2.1.2', 'Runtime torch differs from existing fixed environment')
        _assert_has_ops()
        require(args.device.startswith('cuda:') and torch.cuda.is_available(), 'Probe requires explicit available CUDA device')
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        signature = inspect.signature(KeypointRCNN.__init__)
        require(all(signature.parameters[key].default == value for key, value in CONSTRUCTOR_DEFAULTS.items()),
                'Runtime KeypointRCNN constructor defaults differ from audited source')
        model = assemble_model(torch, resnet50, _resnet_fpn_extractor, KeypointRCNN,
                               FrozenBatchNorm2d, overwrite_eps, args.weights, device)
        frozen_layers = [module for module in model.modules() if isinstance(module, FrozenBatchNorm2d)]
        require(frozen_layers and all(module.eps == 0.0 for module in frozen_layers), 'COCO_V1 FrozenBN epsilon mismatch')
        require(not any(isinstance(module, torch.nn.BatchNorm2d) for module in model.modules()), 'Unexpected ordinary BatchNorm2d')
        torch.cuda.synchronize(device)
        environment = dict(python=sys.version, executable=sys.executable, platform=platform.platform(),
                           torch=torch.__version__, torchvision=torchvision.__version__, av=av.__version__,
                           numpy=np.__version__, cuda=torch.version.cuda, device=str(device),
                           gpu_name=torch.cuda.get_device_name(device))
        effective = dict(min_size=list(model.transform.min_size), max_size=model.transform.max_size,
                         image_mean=list(model.transform.image_mean), image_std=list(model.transform.image_std),
                         rpn_score_thresh=model.rpn.score_thresh, rpn_nms_thresh=model.rpn.nms_thresh,
                         rpn_pre_nms_top_n_test=model.rpn.pre_nms_top_n(), rpn_post_nms_top_n_test=model.rpn.post_nms_top_n(),
                         box_score_thresh=model.roi_heads.score_thresh, box_nms_thresh=model.roi_heads.nms_thresh,
                         box_detections_per_img=model.roi_heads.detections_per_img,
                         frozen_batchnorm_layers=len(frozen_layers), frozen_batchnorm_eps=0.0)
        validate_effective_defaults(effective)
        dump_json(output / 'model_receipt.json', dict(
            architecture='official torchvision COCO_V1 equivalent FrozenBN ResNet50/FPN/KeypointRCNN',
            weights_sha256=weights_sha, weights_path=str(Path(args.weights).resolve()),
            strict_load=True, weights_only=True, network_downloads=False,
            audited_torchvision_version_gate_passed=True, effective_parameter_gate_passed=True,
            environment=environment, explicit_constructor_defaults=CONSTRUCTOR_DEFAULTS,
            effective_defaults=effective, keypoint_names=list(KEYPOINT_NAMES), wrist_indices_zero_based=[9, 10],
            raw_output_retention='All model-returned persons; no additional threshold or selection. Model defaults still limit detections.',
            visibility_note='Returned keypoint v is retained raw and is not treated as reliable visibility evidence.',
            keypoint_source_sha256=sha256(inspect.getfile(KeypointRCNN)),
            backbone_source_sha256=sha256(inspect.getfile(_resnet_fpn_extractor))))
        def infer(rgb):
            prep_at = time.perf_counter()
            require(rgb.dtype == np.uint8 and rgb.ndim == 3 and rgb.shape[2] == 3, 'Expected native uint8 RGB24')
            tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).to(device=device, dtype=torch.float32).div_(255.0)
            torch.cuda.synchronize(device)
            prepare_seconds = time.perf_counter() - prep_at
            call_at = time.perf_counter()
            with torch.inference_mode():
                outputs = model([tensor])
            torch.cuda.synchronize(device)
            model_seconds = time.perf_counter() - call_at
            output_at = time.perf_counter()
            require(isinstance(outputs, list) and len(outputs) == 1 and isinstance(outputs[0], dict), 'Expected batch1 pose output')
            raw, shapes = {}, {}
            for key, value in outputs[0].items():
                require(isinstance(value, torch.Tensor), 'Unexpected non-tensor raw model output')
                shapes[key], raw[key] = list(value.shape), value.detach().cpu().tolist()
            return dict(raw=raw, shapes=shapes, prepare_seconds=prepare_seconds, model_call_seconds=model_seconds,
                        output_prepare_seconds=time.perf_counter() - output_at)
        metrics['prepare_seconds'] = time.perf_counter() - started
        startup_complete = True
        with (output / 'invocations.jsonl').open('x', encoding='utf-8') as claims, (output / 'pose_outputs.jsonl').open('x', encoding='utf-8') as results:
            ledger = InvocationLedger(by_id, jsonl_sink(claims))
            receipts = process_phase(manifest, 'smoke', decoder, infer, ledger, jsonl_sink(results), metrics)
            require(len(ledger.completed) == EXPECTED_SMOKE, 'Smoke did not finish exactly ten unique calls')
            dump_json(output / 'smoke_receipt.json', dict(passed=True, criterion='Schema and identity only; no pose quality gate',
                                                        completed_candidate_ids=sorted(ledger.completed), decoded=receipts))
            receipts += process_phase(manifest, 'remaining', decoder, infer, ledger, jsonl_sink(results), metrics)
            require(ledger.completed == set(by_id) and ledger.claimed == set(by_id), 'Expected exactly 263 unique completed calls')
        dump_json(output / 'decode_receipt.json', dict(media_sha_checks=media_checks, passes=receipts,
                  note='Smoke videos can be decoded again for the remaining phase; no candidate has a repeated model call.'))
        checked_file(args.manifest, args.manifest_sha256)
        checked_file(args.weights, args.weights_sha256)
        status.update(state='completed', passed=True, output_sha256=sha256(output / 'pose_outputs.jsonl'),
                      manifest_sha256=args.manifest_sha256, weights_sha256=args.weights_sha256,
                      code_sha256=sha256(__file__))
        return_code = 0
    except BaseException as error:
        traceback.print_exc()
        status.update(state='failed', passed=False, error_type=type(error).__name__, error=str(error))
        return_code = 1
    finally:
        if not startup_complete:
            metrics['prepare_seconds'] = time.perf_counter() - started
        try:
            peak_cpu = peak_cpu_rss_bytes()
        except Exception:
            peak_cpu = None
        try:
            allocated = None if torch is None or device is None else torch.cuda.max_memory_allocated(device)
            reserved = None if torch is None or device is None else torch.cuda.max_memory_reserved(device)
        except Exception:
            allocated, reserved = None, None
        status.update(finished_unix=time.time(), elapsed_seconds=time.perf_counter() - started,
                      metrics=metrics, claimed_model_calls=0 if ledger is None else len(ledger.claimed),
                      completed_model_calls=0 if ledger is None else len(ledger.completed),
                      peak_cpu_rss_bytes=peak_cpu, peak_gpu_allocated_bytes=allocated, peak_gpu_reserved_bytes=reserved,
                      timing_note='decode_seconds is a subset of prepare_seconds; model time is CUDA-synchronized batch1. This is not full-pipeline FPS.')
        dump_json(output / 'run_status.json', status)
        (output / 'exit_code.txt').write_text(str(return_code) + '\n', encoding='utf-8')
    return return_code


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'manifest-sha256', 'weights', 'weights-sha256', 'native-root', 'output'):
        parser.add_argument('--' + name, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / 'pid.txt').write_text(str(os.getpid()) + '\n', encoding='utf-8')
    dump_json(output / 'command.json', dict(argv=sys.argv if argv is None else argv, cwd=str(Path.cwd()), executable=sys.executable))
    with (output / 'console.log').open('x', encoding='utf-8') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        return_code = run_probe(args, output)
    print(json.dumps(dict(run_directory=str(output), exit_code=return_code)))
    return return_code


if __name__ == '__main__':
    raise SystemExit(main())
