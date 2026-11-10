"""Small candidate-context heads; backbone outputs remain source-fold frozen."""
import math

import torch
from torch import nn


def pack_context(windows, index):
    width = max(len(w['member_rows']) for w in windows)
    padded, valid, past, future = [], [], [], []
    for center, window in enumerate(windows):
        if window['center_row_index'] != center:
            raise ValueError('One ordered window is required per center')
        members = list(window['member_rows'])
        row = index[center]
        if center not in members:
            raise ValueError('Missing center')
        for member in members:
            other = index[member]
            if (row['video_id'], row['view']) != (other['video_id'], other['view']):
                raise ValueError('Context crosses video or observation view')
            if (member < center) != (other['native_pts_seconds'] < row['native_pts_seconds']):
                raise ValueError('Candidate indexing does not follow native time')
        pad = members + [center] * (width - len(members))
        yes = [True] * len(members) + [False] * (width - len(members))
        padded.append(pad)
        valid.append(yes)
        past.append([ok and m < center for ok, m in zip(yes, pad)])
        future.append([ok and m > center for ok, m in zip(yes, pad)])
    return tuple(torch.tensor(value, dtype=dtype) for value, dtype in
                 ((padded, torch.long), (valid, torch.bool), (past, torch.bool), (future, torch.bool)))


class ContextHead(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'pool_control':
            size = 288
        elif kind == 'temporal_attention':
            self.query = nn.Linear(96, 16, bias=False)
            self.key = nn.Linear(96, 16, bias=False)
            self.scale = nn.LayerNorm(96)
            size = 290
        else:
            raise ValueError(kind)
        self.classifier = nn.Sequential(nn.Linear(size, 64), nn.ReLU(), nn.Linear(64, 3))

    def forward(self, embeddings, packed, rows):
        indices, valid, past, future = (part[rows] for part in packed)
        center = embeddings[rows]
        values = embeddings[indices]
        if self.kind == 'pool_control':
            mean = (values * valid[:, :, None]).sum(1) / valid.sum(1)[:, None]
            maximum = values.masked_fill(~valid[:, :, None], -torch.inf).amax(1)
            return self.classifier(torch.cat((center, mean, maximum), dim=-1))
        query = self.query(self.scale(center))
        key = self.key(self.scale(values))
        attention = (query[:, None] * key).sum(-1) / math.sqrt(16)
        available, pooled = [], []
        for side in (past, future):
            has = side.any(1)
            # The true center is always valid; use it only if this side is empty.
            mask = side | ((~has[:, None]) & (indices == rows[:, None]) & valid)
            weight = torch.softmax(attention.masked_fill(~mask, -torch.inf), dim=1)
            pooled.append((weight[:, :, None] * values).sum(1) - center)
            available.append(has.to(center.dtype)[:, None])
        return self.classifier(torch.cat((center, *pooled, *available), dim=-1))
