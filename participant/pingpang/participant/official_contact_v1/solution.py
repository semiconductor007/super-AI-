"""Detector-package ablation. Event/table/wrist methods are inherited unchanged.

This compares official ONNX+preprocessing+decoding against trained BlurBall's
whole detector package, not just weights or architectures in isolation.
"""
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

from core.trt import load_or_build
from participant.ball_detector import BallDetector
from participant.contact_lazy_v3.solution import Solution as LazySolution
from participant.table_contact_v2.solution import ROOT
from participant.table_contact_v2.table import TableLocator
from participant.table_contact_v2.wrists import WristFilter
from .stream import OfficialStream

OFFICIAL_ONNX_SHA256 = 'a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
FROZEN_V2_CONFIG_SHA256 = 'e19943d47bbd02852a7a2d2f724107e131d74317615c84f6745c2cbd789502df'


class Solution(LazySolution):
    def prepare(self, context):
        base = ROOT / 'configs/table_contact_v2.json'
        if hashlib.sha256(base.read_bytes()).hexdigest() != FROZEN_V2_CONFIG_SHA256:
            raise ValueError('Frozen A0 config changed')
        self.config = json.loads(base.read_text())
        self.lazy_config = json.loads((ROOT / 'configs/contact_lazy_v3.json').read_text())
        if self.lazy_config['frozen_v2_config_sha256'] != FROZEN_V2_CONFIG_SHA256:
            raise ValueError('Lazy configuration no longer pins frozen A0')
        self.mode = os.environ.get('TABLE_CONTACT_MODE', self.config['event_mode'])
        if self.mode != 'independent_wrists':
            raise ValueError('Foundation ablation requires frozen independent_wrists')
        paths = {}
        for key in ('table', 'pose'):
            entry = self.config[key]
            path = (ROOT / entry['path']).resolve(strict=True)
            if not path.is_relative_to(ROOT) or hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
                raise ValueError(f'{key} checkpoint path/hash changed')
            paths[key] = path
        onnx = ROOT / 'weights/ball.onnx'
        if hashlib.sha256(onnx.read_bytes()).hexdigest() != OFFICIAL_ONNX_SHA256:
            raise ValueError('Original official ONNX changed')
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = True
        torch.cuda.set_device(0)
        cache = Path(os.environ.get('OFFICIAL_FOUNDATION_CACHE', str(Path(context.output_dir) / 'trt_cache')))
        model, how = load_or_build(onnx, cache, input_name='input', shape=(1, 9, 288, 512), log=print)
        detector = BallDetector(model.infer, onnx)
        detector.detect(np.zeros((288, 512, 3), np.uint8), 512, 288)
        # Inherited lifecycle uses predictor.device only for memory diagnostics.
        self.predictor = SimpleNamespace(device=torch.device('cuda:0'))
        self.stream = OfficialStream(detector)
        self.locator = TableLocator(paths['table'], self.predictor.device)
        self.wrists = WristFilter(paths['pose'], 'cuda:1' if torch.cuda.device_count() > 1 else 'cuda:0', self.config['pose'])
        self.output = Path(context.output_dir) / 'diagnostics'
        self.output.mkdir(parents=True, exist_ok=True)
        context.info.update(
            backend=f'official_tensorrt_{how}_frozen_lazy_v3', event_mode=self.mode,
            config=self.config, lazy_config=self.lazy_config,
            config_ball_entry_role='A0 comparison reference only; trained ball weight NOT loaded',
            actual_ball=dict(path=str(onnx), sha256=OFFICIAL_ONNX_SHA256,
                             detector='unchanged participant.ball_detector.BallDetector',
                             frame_alignment='received_fid-1; negative prefill discarded; final original row missing',
                             final_frame_padding=False, heatmap_threshold=0.7),
            event_methods_inherited_from='participant.contact_lazy_v3.solution.Solution',
            table_pose_weights_unchanged=True, runtime_external_experiment_paths=False,
            runtime_code_root=str(ROOT), engine_cache=str(cache),
            event_development_public_gt_used=True, training=False)
        (self.output / 'effective_config.json').write_text(json.dumps(context.info, ensure_ascii=False, indent=2))
