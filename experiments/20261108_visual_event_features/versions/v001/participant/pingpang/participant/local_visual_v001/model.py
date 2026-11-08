"""Frozen image features augment the original dense context model.

Only the 576-to-16 projection and 18 extra input channels are new.  Temporal
layers, context pooling, summary branch and event head are inherited unchanged.
"""
import torch
from torch import nn
from torch.nn import functional as F

from ..dense_context_v001.model import DenseContextModel, CLASSES

VISUAL_DIM = 576
PROJECTED_DIM = 16
DELTA_UNIT_SECONDS = .04


class _SplitInputProjection(nn.Conv1d):
    """The original 23-channel arithmetic is retained at initialization."""
    def forward(self, values):
        trajectory = F.conv1d(values[:, :23], self.weight[:, :23].contiguous(), self.bias)
        visual = F.conv1d(values[:, 23:], self.weight[:, 23:].contiguous(), None)
        return trajectory + visual


class VisualDenseContextModel(DenseContextModel):
    def __init__(self):
        super().__init__()
        original = self.project
        # Additional initialization must not advance the paired control's RNG.
        state = torch.random.get_rng_state()
        try:
            self.visual_project = nn.Sequential(nn.Linear(VISUAL_DIM, PROJECTED_DIM), nn.SiLU())
            self.project = _SplitInputProjection(23 + PROJECTED_DIM + 2, 32, 1)
            with torch.no_grad():
                self.project.weight.zero_()
                self.project.weight[:, :23].copy_(original.weight)
                self.project.bias.copy_(original.bias)
        finally:
            torch.random.set_rng_state(state)

    def encode(self, inputs, summary):
        """inputs=(trajectory, unique_frames, slot_indices, mask, actual_delta).

        unique_frames are normalized frozen embeddings, never model scores.
        The shared projection runs once per unique frame in this active batch.
        Slot deltas are actual frame PTS minus candidate PTS, in seconds.
        """
        sequence, frames, indices, mask, delta_seconds = inputs
        if sequence.ndim != 3 or sequence.shape[1:] != (15, 23):
            raise ValueError("Expected the unchanged 15 by 23 trajectory input")
        if frames.ndim != 2 or frames.shape[1] != VISUAL_DIM:
            raise ValueError("Expected frozen 576-dimensional frame features")
        if indices.shape != sequence.shape[:2] or mask.shape != indices.shape or delta_seconds.shape != indices.shape:
            raise ValueError("Visual slot shape differs from the trajectory sequence")
        visible = mask.to(sequence.dtype)
        projected = self.visual_project(frames)[indices] * visible.unsqueeze(-1)
        delta = (delta_seconds / DELTA_UNIT_SECONDS) * visible
        augmented = torch.cat((sequence, projected, visible.unsqueeze(-1), delta.unsqueeze(-1)), dim=-1)
        return super().encode(augmented, summary)
