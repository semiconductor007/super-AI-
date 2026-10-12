"""E01b: keep E01's selected region, estimate its center near its peak."""
from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from .ball_detector import BallDetector, OUT_CHANNEL, SCORE_TH
from .ball_detector_e01 import HeatmapCandidate, extract_candidates

# Frozen before diagnostics: a 5x5 square in heatmap pixels, not image pixels.
PEAK_RADIUS = 2


def decode_peak_window(heat: np.ndarray, orig_w: int, orig_h: int) -> HeatmapCandidate | None:
    """Only center changes; confidence, mass, area and selected region are E01's.

    Peak ties choose the first raster pixel within the selected region. The
    square is clipped at image borders and excludes other connected regions.
    Region mass and area describe the whole region, not the local window.
    """
    heat = np.asarray(heat)
    candidates = extract_candidates(heat, orig_w, orig_h)
    if not candidates:
        return None
    selected = candidates[0]
    _, labels = cv2.connectedComponents((heat > SCORE_TH).astype(np.uint8), connectivity=8)
    region = labels.ravel()[selected.first_pixel]
    ys, xs = np.nonzero(labels == region)
    weights = heat[ys, xs].astype(np.float64)
    # np.nonzero returns row-major order; argmax resolves equal peaks stably.
    peak_index = int(np.argmax(weights))
    px, py = xs[peak_index], ys[peak_index]
    keep = (np.abs(xs - px) <= PEAK_RADIUS) & (np.abs(ys - py) <= PEAK_RADIUS)
    local_weights = weights[keep]
    mass = float(local_weights.sum())
    x = float(np.dot(xs[keep], local_weights) / mass * orig_w / heat.shape[1])
    y = float(np.dot(ys[keep], local_weights) / mass * orig_h / heat.shape[0])
    return replace(selected, x=x, y=y)


class BallDetectorE01b(BallDetector):
    def detect(self, frame_rgb: np.ndarray, orig_w: int, orig_h: int) -> dict | None:
        self._buf.append(self._normalize(frame_rgb))
        self._buf = self._buf[-3:]
        inp = np.concatenate(self._buf, axis=0)[None]
        point = decode_peak_window(self._infer(inp)[0, OUT_CHANNEL], orig_w, orig_h)
        return {"x": point.x, "y": point.y, "conf": point.conf} if point else None
