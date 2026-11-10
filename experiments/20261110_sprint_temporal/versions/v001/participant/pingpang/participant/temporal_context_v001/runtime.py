"""Replace only dense aggregation; preserve upstream features and downstream flow."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from participant.event_decision_v001 import normalization, trajectory_features
from .head import ContextHead


def ordered_context(windows):
    """Runtime pools are native-time ordered; never convert indices into durations."""
    width = max(len(window['member_rows']) for window in windows)
    indices, valid, past, future = [], [], [], []
    for center, window in enumerate(windows):
        members = list(window['member_rows'])
        if window['center_row_index'] != center or center not in members:
            raise ValueError('One native-ordered context is required per center')
        padded = members + [center] * (width - len(members))
        mask = [True] * len(members) + [False] * (width - len(members))
        indices.append(padded)
        valid.append(mask)
        past.append([ok and row < center for ok, row in zip(mask, padded)])
        future.append([ok and row > center for ok, row in zip(mask, padded)])
    return tuple(torch.tensor(value, dtype=dtype) for value, dtype in
        ((indices, torch.long), (valid, torch.bool), (past, torch.bool), (future, torch.bool)))


class Runtime:
    def __init__(self, base_runtime, head_path, base_weight_path):
        checkpoint = torch.load(Path(head_path), map_location='cpu', weights_only=True)
        actual = hashlib.sha256(Path(base_weight_path).read_bytes()).hexdigest()
        if checkpoint['base_weight_sha256'] != actual:
            raise ValueError('Context head was fitted to a different dense encoder')
        self.base = base_runtime
        self.head = ContextHead(checkpoint['kind']).cpu().eval()
        self.head.load_state_dict(checkpoint['head'], strict=True)
        self.kind = checkpoint['kind']

    def probabilities(self, sequence, summary, windows):
        if not len(sequence):
            if windows:
                raise ValueError('Empty observations cannot have candidate windows')
            return np.empty((0, 3), dtype=np.float32)
        if len(windows) != len(sequence):
            raise ValueError('Window and candidate counts differ')
        packed = ordered_context(windows)
        x = torch.from_numpy(normalization.transform(sequence, self.base.statistics['sequence'], 'tcn'))
        z = torch.from_numpy(trajectory_features.transform(summary, self.base.statistics['summary']))
        with torch.inference_mode():
            features = torch.cat([self.base.model.encode(x[i:i+512], z[i:i+512])
                                  for i in range(0, len(x), 512)])
            logits = torch.cat([self.head(features, packed, torch.arange(i, min(i+512, len(x))))
                                for i in range(0, len(x), 512)])
            return torch.softmax(logits, -1).numpy()
