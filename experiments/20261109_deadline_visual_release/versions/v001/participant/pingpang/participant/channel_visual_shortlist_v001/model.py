"""Classify an observed ball's contact using aligned local RGB crops."""

import torch
from torch import nn


CLASSES = ("table_contact", "racket_hit", "background")
RGB_SHAPE = (3, 2, 3, 32, 32)


class ContactVisualModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(3, 8, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(8, 12, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.AvgPool2d(2),
            nn.Flatten(),
            nn.Linear(12 * 4 * 4, 24),
            nn.SiLU(),
        )
        self.contact = nn.Sequential(nn.Linear(5 * 2 * 24 + 6, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, rgb, time_features):
        """Encode fixed-center crops and signed feature differences in time order.

        rgb has axes candidate, time, crop scale, RGB, height, width. Each
        time slot carries its actual relative seconds and an availability flag.
        """
        if rgb.ndim != 6 or tuple(rgb.shape[1:]) != RGB_SHAPE or rgb.dtype != torch.uint8:
            raise ValueError("Expected uint8 RGB in candidate/time/scale/channel/height/width order")
        if time_features.shape != (len(rgb), 3, 2):
            raise ValueError("Expected relative seconds and availability for each time slot")
        pixels = rgb.reshape(-1, 3, 32, 32).float().div(127.5).sub(1.0)
        frames = self.spatial(pixels).reshape(len(rgb), 3, 48)
        valid = time_features[:, :, 1:2].to(frames.dtype)
        frames = frames * valid
        changes = (frames[:, 1:] - frames[:, :-1]) * valid[:, 1:] * valid[:, :-1]
        times = torch.cat((time_features[:, :, :1] * valid / .08, valid), dim=-1)
        return self.contact(torch.cat((frames.flatten(1), changes.flatten(1), times.flatten(1)), dim=1))
