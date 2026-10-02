"""RGB, original-frame-number-preserving inference for official BlurBall.

Dependencies: torch >= 2.1.2, numpy, opencv-python. No torchvision/Hydra.
The unchanged architecture is vendored from upstream commit
2f0f5496f7ba4b5b1a36790749935121b2ce972d (MIT, see vendor/LICENSE.md).
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import torch

from .vendor.blurball import BlurBall

class AttributeConfig(dict):
    """Minimal OmegaConf-compatible reads needed by the unchanged model.

    Upstream mixes cfg['MODEL']['EXTRA'] and cfg.MODEL.EXTRA, including for
    the zero-layer DECONV block. Recursively adapt both forms without Hydra.
    """

    def __init__(self, values):
        super().__init__((key, self._convert(value)) for key, value in values.items())

    @classmethod
    def _convert(cls, value):
        if isinstance(value, dict):
            return cls(value)
        if isinstance(value, list):
            return [cls._convert(item) for item in value]
        return value

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


MODEL_CONFIG = AttributeConfig({
    'name': 'blurball', 'frames_in': 3, 'frames_out': 3,
    'inp_height': 288, 'inp_width': 512, 'out_height': 288, 'out_width': 512,
    'rgb_diff': False, 'out_scales': [0],
    'MODEL': {'EXTRA': {
        'FINAL_CONV_KERNEL': 1, 'PRETRAINED_LAYERS': ['*'],
        'STEM': {'INPLANES': 64, 'STRIDES': [1, 1]},
        'STAGE1': {'NUM_MODULES': 1, 'NUM_BRANCHES': 1, 'BLOCK': 'BOTTLENECK',
                   'NUM_BLOCKS': [1], 'NUM_CHANNELS': [32], 'FUSE_METHOD': 'SUM'},
        'STAGE2': {'NUM_MODULES': 1, 'NUM_BRANCHES': 2, 'BLOCK': 'BASIC',
                   'NUM_BLOCKS': [2, 2], 'NUM_CHANNELS': [16, 32], 'FUSE_METHOD': 'SUM'},
        'STAGE3': {'NUM_MODULES': 1, 'NUM_BRANCHES': 3, 'BLOCK': 'BASIC',
                   'NUM_BLOCKS': [2, 2, 2], 'NUM_CHANNELS': [16, 32, 64], 'FUSE_METHOD': 'SUM'},
        'STAGE4': {'NUM_MODULES': 1, 'NUM_BRANCHES': 4, 'BLOCK': 'BASIC',
                   'NUM_BLOCKS': [2, 2, 2, 2], 'NUM_CHANNELS': [16, 32, 64, 128],
                   'FUSE_METHOD': 'SUM'},
        'DECONV': {'NUM_DECONVS': 0, 'KERNEL_SIZE': [], 'NUM_BASIC_BLOCKS': 2},
    }, 'INIT_WEIGHTS': True},
})
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


@dataclass
class PreparedFrame:
    frame_id: int
    tensor: np.ndarray
    inverse_affine: np.ndarray
    width: int
    height: int


def preprocess_rgb(frame_rgb: np.ndarray, frame_id: int = 0) -> PreparedFrame:
    """Match official training/eval affine transform and ImageNet RGB norm.

    At 1920x1080 or 1280x720 this maps directly to 512x288. Unlike a
    generic cv2.resize, warpAffine retains the upstream coordinate convention.
    """
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Expected H x W x 3 uint8 RGB frame')
    height, width = frame.shape[:2]
    if min(height, width) < 1:
        raise ValueError('Empty frame')
    scale = 512.0 / max(width, height)
    forward = np.asarray([[scale, 0, 256.0 - scale * width / 2.0],
                          [0, scale, 144.0 - scale * height / 2.0]], dtype=np.float64)
    inverse = cv2.invertAffineTransform(forward)
    small = cv2.warpAffine(frame, forward, (512, 288), flags=cv2.INTER_LINEAR)
    chw = np.ascontiguousarray(small.transpose(2, 0, 1), dtype=np.float32)
    chw /= np.float32(255.0)
    chw -= MEAN
    chw /= STD
    return PreparedFrame(int(frame_id), chw, inverse, width, height)


def decode_heatmap(heatmap: np.ndarray, frame: PreparedFrame, threshold: float,
                   max_candidates: int = 16) -> list[dict]:
    """Decode connected components, weighted centers and blur principal axes.

    ``score`` is the component heatmap MASS (official ranking), not a
    probability. ``confidence`` is its peak sigmoid value, in [0, 1].
    ``blur_length`` is full endpoint-to-endpoint length in original pixels;
    upstream's ``length`` value is HALF this extent in model pixels.
    """
    if float(heatmap.max()) <= threshold:
        return []
    mask = np.asarray(heatmap > threshold, dtype=np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    candidates = []
    affine = frame.inverse_affine
    for label in range(1, count):
        left, top, width, height, area = map(int, stats[label])
        ys, xs = np.where(labels[top:top+height, left:left+width] == label)
        xs = xs + left
        ys = ys + top
        weights = heatmap[ys, xs]
        mass = float(weights.sum())
        if mass <= 0:
            continue
        cx = float(np.dot(xs, weights) / mass)
        cy = float(np.dot(ys, weights) / mass)
        x, y = affine @ np.asarray([cx, cy, 1.0])
        if not (0 <= x < frame.width and 0 <= y < frame.height):
            continue
        angle = 0.0
        extent = 0.0
        model_extent = 0.0
        if area >= 2:
            coords = np.column_stack([xs, ys]).astype(np.float32)
            mean, axes = cv2.PCACompute(coords, mean=None, maxComponents=1)
            axis = axes[0]
            projected = (coords - mean) @ axis
            model_extent = float(projected.max() - projected.min())
            original_vector = affine[:, :2] @ (axis * model_extent)
            extent = float(np.linalg.norm(original_vector))
            angle = float(np.degrees(np.arctan2(original_vector[1], original_vector[0])))
            angle = (angle + 90.0) % 180.0 - 90.0
        candidates.append({
            'x': float(x), 'y': float(y), 'score': mass,
            'confidence': float(weights.max()), 'area': area,
            'blur_angle_deg': angle, 'blur_length': extent,
            'blur_half_length_model': model_extent / 2.0,
        })
    candidates.sort(key=lambda item: item['score'], reverse=True)
    return candidates[:max_candidates]


class BlurBallPredictor:
    """Load official weights strictly and run batches of 3 RGB frames."""

    def __init__(self, weights: str | Path, device: str = 'cuda:0',
                 threshold: float = 0.5, amp: bool = True,
                 max_candidates: int = 16):
        if not 0 < threshold < 1:
            raise ValueError('threshold must be in (0, 1)')
        self.device = torch.device(device)
        if self.device.type == 'cuda' and not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but torch.cuda.is_available() is False')
        self.threshold = float(threshold)
        self.amp = bool(amp and self.device.type == 'cuda')
        self.max_candidates = int(max_candidates)
        self.model = BlurBall(MODEL_CONFIG)
        checkpoint = torch.load(str(weights), map_location='cpu', weights_only=True)
        state = checkpoint.get('model_state_dict', checkpoint)
        # DataParallel-trained exports may prefix all parameter names.
        if state and all(key.startswith('module.') for key in state):
            state = {key[7:]: value for key, value in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.checkpoint_metadata = {
            key: value for key, value in checkpoint.items()
            if key != 'model_state_dict' and isinstance(value, (str, int, float, bool))
        }

    @torch.inference_mode()
    def warmup(self, batch_size: int = 1) -> None:
        zeros = torch.zeros((batch_size, 9, 288, 512), device=self.device)
        context = torch.autocast('cuda', dtype=torch.float16) if self.amp else nullcontext()
        with context:
            self.model(zeros)
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.inference_mode()
    def infer_prepared(self, windows: list[list[PreparedFrame]]) -> list[list[list[dict]]]:
        if not windows:
            return []
        if any(len(window) != 3 for window in windows):
            raise ValueError('Every MIMO window must contain exactly 3 frames')
        batch_np = np.stack([np.concatenate([frame.tensor for frame in window], axis=0)
                             for window in windows])
        batch = torch.from_numpy(batch_np).to(self.device)
        context = torch.autocast('cuda', dtype=torch.float16) if self.amp else nullcontext()
        with context:
            logits = self.model(batch)[0]
        probabilities = logits.float().sigmoid().cpu().numpy()
        return [[decode_heatmap(probabilities[i, j], frame, self.threshold,
                                self.max_candidates)
                 for j, frame in enumerate(window)] for i, window in enumerate(windows)]

    def predict_windows(self, windows_rgb: Iterable[Iterable[np.ndarray]],
                        frame_ids: Iterable[Iterable[int]] | None = None) -> list:
        windows = [list(window) for window in windows_rgb]
        identifiers = (list(frame_ids) if frame_ids is not None
                       else [range(i*3, i*3+3) for i in range(len(windows))])
        if len(identifiers) != len(windows):
            raise ValueError('frame_ids and windows length mismatch')
        prepared = []
        for window, ids in zip(windows, identifiers):
            ids = list(ids)
            if len(ids) != len(window):
                raise ValueError('frame_ids and window length mismatch')
            prepared.append([preprocess_rgb(frame, fid) for frame, fid in zip(window, ids)])
        return self.infer_prepared(prepared)


class BlurBallStream:
    """Bounded-memory per-frame + finish interface preserving frame IDs.

    step=3 processes disjoint triplets (fast). step=1 evaluates every valid
    triplet, and chooses the highest-mass candidate across the up-to-three
    predictions for a frame, matching upstream's basic candidate selection.
    No frames are deleted or interpolated. For clips shorter than three or a
    step=3 tail, only model inputs are padded; synthetic outputs are discarded.
    """

    def __init__(self, predictor: BlurBallPredictor, step: int = 3, batch_size: int = 4):
        if step not in (1, 3) or batch_size < 1:
            raise ValueError('step must be 1 or 3, batch_size must be positive')
        self.predictor = predictor
        self.step = step
        self.batch_size = batch_size
        self.reset()

    def reset(self) -> None:
        self._buffer = []
        self._pending = []
        self._candidates = OrderedDict()
        self._last_id = None
        self._seen_windows = 0
        self._finished = False

    def push(self, frame_rgb: np.ndarray, frame_id: int) -> list[dict]:
        if self._finished:
            raise RuntimeError('Call reset() before starting a new video')
        fid = int(frame_id)
        if self._last_id is not None and fid <= self._last_id:
            raise ValueError('frame_id must strictly increase within one video')
        self._last_id = fid
        self._buffer.append(preprocess_rgb(frame_rgb, fid))
        if len(self._buffer) == 3:
            self._pending.append((list(self._buffer), 3))
            self._seen_windows += 1
            self._buffer = self._buffer[self.step:]
        if len(self._pending) >= self.batch_size:
            return self._run_pending()
        return []

    def _emit(self, fid: int) -> dict:
        candidates = self._candidates.pop(fid)
        candidates.sort(key=lambda item: item['score'], reverse=True)
        candidates = candidates[:self.predictor.max_candidates]
        selected = candidates[0] if candidates else None
        result = {'frame_id': fid, 'visible': bool(selected),
                  'x': None, 'y': None, 'confidence': 0.0, 'score': 0.0,
                  'blur_angle_deg': None, 'blur_length': None,
                  'candidates': candidates}
        if selected is not None:
            result.update(selected)
        return result

    def _run_pending(self) -> list[dict]:
        pending = self._pending
        self._pending = []
        decoded = self.predictor.infer_prepared([window for window, _ in pending])
        finalize = []
        for (window, real_count), predictions in zip(pending, decoded):
            for frame, candidates in zip(window[:real_count], predictions[:real_count]):
                self._candidates.setdefault(frame.frame_id, []).extend(candidates)
            if self.step == 3:
                finalize.extend(frame.frame_id for frame in window[:real_count])
            else:
                finalize.append(window[0].frame_id)
        return [self._emit(fid) for fid in finalize]

    def finish(self) -> list[dict]:
        if self._finished:
            return []
        self._finished = True
        # A step=1 tail is already covered by the last full window.
        if self._buffer and (self.step == 3 or self._seen_windows == 0):
            real_count = len(self._buffer)
            window = list(self._buffer)
            while len(window) < 3:
                window.append(window[-1])
            self._pending.append((window, real_count))
        result = self._run_pending() if self._pending else []
        result.extend(self._emit(fid) for fid in list(self._candidates))
        self._buffer = []
        return result
