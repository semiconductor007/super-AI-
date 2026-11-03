"""Old small-head architectures, freshly initialized for an explicit input dim.

The TCN retains 32 channels, symmetric residual convolutions at dilations
1/2/4, and two conditional-contact classes. Its receptive field is 15 input
steps. Input-step duration and missing-observation features belong to a future
feature protocol; this module makes no FPS, PTS or native-frame conversion.

The MLP retains one 64-unit ReLU hidden layer and three output classes. Neither
head implements event selection, z_known gating, normalization or training.
The old TCN used (racket_hit, landing). This fresh reconstruction deliberately
uses (table_contact, racket_hit), matching the first two MLP classes; old TCN
weights are therefore also incompatible by class semantics and are not loaded.
"""
from __future__ import annotations

import torch
from torch import nn

CONTACT_CLASSES = ("table_contact", "racket_hit")
THREE_CLASSES = ("table_contact", "racket_hit", "background")


def _input_dim(value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("input_dim must be a positive integer")
    return value


def _check_input(x, input_dim, ranks):
    if not isinstance(x, torch.Tensor) or x.ndim not in ranks:
        raise ValueError(f"Expected a floating tensor with rank in {ranks}")
    if x.shape[-1] != input_dim or any(n == 0 for n in x.shape):
        raise ValueError("Empty input or last dimension differs from input_dim")
    if not x.is_floating_point() or not bool(torch.isfinite(x).all()):
        raise ValueError("Head input must be finite floating-point features")


class TemporalContactHead(nn.Module):
    """[T,D] -> [T,2], or [B,T,D] -> [B,T,2]; symmetric, not causal.

    The last output axis follows CONTACT_CLASSES. A score is conditional on
    contact under the original training task; it is not event existence proof.
    Boundary convolutions use zero padding, exactly as in the old architecture.
    """

    classes = CONTACT_CLASSES
    width = 32
    dilations = (1, 2, 4)
    receptive_field_steps = 15

    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = _input_dim(input_dim)
        self.project = nn.Conv1d(self.input_dim, self.width, 1)
        self.layers = nn.ModuleList(
            nn.Conv1d(self.width, self.width, 3, padding=d, dilation=d)
            for d in self.dilations
        )
        self.classifier = nn.Conv1d(self.width, len(self.classes), 1)

    def forward(self, x):
        _check_input(x, self.input_dim, (2, 3))
        unbatched = x.ndim == 2
        batch = x.unsqueeze(0) if unbatched else x
        h = self.project(batch.transpose(1, 2))
        for layer in self.layers:
            h = h + torch.nn.functional.silu(layer(h))
        logits = self.classifier(h).transpose(1, 2)
        return logits[0] if unbatched else logits


class ThreeClassMLP(nn.Module):
    """Independent feature rows [...,D] -> [...,3], ordered by THREE_CLASSES.

    This is the old three-class DS architecture, not its deeper binary head.
    No pretrained weights or z-dependent deletion rule are loaded or applied.
    """

    classes = THREE_CLASSES
    width = 64

    def __init__(self, input_dim):
        super().__init__()
        self.input_dim = _input_dim(input_dim)
        self.hidden = nn.Linear(self.input_dim, self.width)
        self.output = nn.Linear(self.width, len(self.classes))

    def forward(self, x):
        _check_input(x, self.input_dim, (2, 3))
        return self.output(torch.relu(self.hidden(x)))
