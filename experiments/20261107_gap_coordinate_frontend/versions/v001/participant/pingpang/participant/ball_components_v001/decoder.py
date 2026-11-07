"""Fixed-threshold ball heatmap components; no temporal or GT-based selection.

The official all-pixel center remains available as a separate comparator.
The largest-mass component is an experimental fixed rule, not an adopted detector.
"""
from __future__ import annotations

import cv2
import numpy as np

THRESHOLD = 0.7


def _point(heat, mask, width, height):
    ys, xs = np.nonzero(mask)
    weights = heat[ys, xs].astype(np.float64)
    mass = float(weights.sum())
    return dict(x=float((xs * weights).sum() / mass) * width / heat.shape[1],
                y=float((ys * weights).sum() / mass) * height / heat.shape[0],
                conf=float(weights.max()), mass=mass, area=int(len(xs)))


def decode(heatmap, width, height):
    """Return all-pixel center, every 8-connected blob, and largest-mass blob.

    Coordinates are in the original image. Equal masses prefer the lower
    connected-component label. Empty heatmaps produce no location.
    """
    heat = np.asarray(heatmap)
    if heat.ndim != 2 or not np.isfinite(heat).all() or width <= 0 or height <= 0:
        raise ValueError("Expected a finite 2D heatmap and positive image size")
    mask = heat > THRESHOLD
    if not mask.any():
        return dict(all_pixel=None, components=[], largest_mass=None)
    all_pixel = _point(heat, mask, width, height)
    count, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    components = [dict(component_id=i, **_point(heat, labels == i, width, height))
                  for i in range(1, count)]
    largest = max(components, key=lambda p: (p["mass"], -p["component_id"]))
    return dict(all_pixel=all_pixel, components=components, largest_mass=dict(largest))
