"""Bounded same-native-frame aggregation of already-computed heatmap channels."""
from __future__ import annotations

import math
import numpy as np


class ChannelAccumulator:
    def __init__(self, width, height, pts_seconds, decode_fn):
        self.width, self.height = width, height
        self.pts = pts_seconds
        self.decode = decode_fn
        self.pending = {}
        self.next_input = 0
        self.peak_pending_frames = 0

    def push(self, heat, input_frame):
        heat = np.asarray(heat)
        if heat.ndim == 4 and heat.shape[0] == 1:
            heat = heat[0]
        if heat.ndim != 3 or heat.shape[0] != 3 or not np.isfinite(heat).all():
            raise ValueError("Expected three finite heatmaps")
        if input_frame != self.next_input or input_frame >= len(self.pts):
            raise ValueError("Input sequence does not match native frame metadata")
        self.next_input += 1
        channels = []
        for channel in range(3):
            native = input_frame - 2 + channel
            decoded = self.decode(heat[channel], self.width, self.height)
            row = dict(channel=channel, native_frame=native if native >= 0 else None,
                is_padding=native < 0, native_pts_seconds=self.pts[native] if native >= 0 else None,
                input_window_padding_frames=max(0, 2 - input_frame), **decoded)
            channels.append(row)
            if native < 0:
                continue
            if native not in self.pending:
                self.pending[native] = dict(total=np.zeros(heat.shape[1:], np.float64), samples=[])
            item = self.pending[native]
            item["total"] += heat[channel]
            item["samples"].append(dict(input_frame=input_frame, channel=channel,
                input_window_padding_frames=row["input_window_padding_frames"],
                all_pixel=decoded["all_pixel"], component_count=len(decoded["components"])))
        self.peak_pending_frames = max(self.peak_pending_frames, len(self.pending))
        completed = [self._emit(frame) for frame in sorted(self.pending) if frame <= input_frame - 2]
        return dict(input_frame=input_frame, input_pts_seconds=self.pts[input_frame], channels=channels), completed

    def _emit(self, frame):
        item = self.pending.pop(frame)
        samples = item["samples"]
        averaged = self.decode(item["total"] / len(samples), self.width, self.height)
        visible = [s["all_pixel"] for s in samples if s["all_pixel"] is not None]
        disagreement = max((math.hypot(a["x"] - b["x"], a["y"] - b["y"])
                            for a in visible for b in visible), default=None)
        return dict(native_frame=frame, native_pts_seconds=self.pts[frame],
            averaging_count=len(samples), available_channels=[s["channel"] for s in samples],
            samples=samples, all_pixel=averaged["all_pixel"], components=averaged["components"],
            largest_mass=averaged["largest_mass"], maximum_center_disagreement_px=disagreement,
            maximum_center_disagreement_over_height=disagreement / self.height if disagreement is not None else None,
            detection_presence_disagreement=0 < len(visible) < len(samples),
            mean_is_diagnostic_hypothesis=True)

    def finish(self):
        if self.next_input != len(self.pts):
            raise ValueError("Native video ended before expected frame count")
        result = [self._emit(frame) for frame in sorted(self.pending)]
        return result
