"""Local RGB inputs using the frozen visual head's training crop contract."""
from bisect import bisect_left

import numpy as np


def frame_ids(pts, center):
    result = []
    for offset in (-0.08, 0.0, 0.08):
        if offset == 0:
            result.append(center)
            continue
        target = pts[center] + offset
        if target < pts[0] - 1e-8 or target > pts[-1] + 1e-8:
            result.append(None)
            continue
        lo, hi = (0, center) if offset < 0 else (center + 1, len(pts))
        index = bisect_left(pts, target, lo, hi)
        options = [i for i in (index - 1, index) if lo <= i < hi]
        selected = min(options, key=lambda i: (abs(pts[i] - target), i), default=None)
        if selected is not None and abs(pts[selected] - target) > 0.04 + 1e-8:
            selected = None
        result.append(selected)
    return result


def crop_geometry(height):
    for scale in (80, 192):
        side = max(32, round(scale * height / 720))
        edges = np.arange(33) * side // 32
        widths = np.diff(edges).astype(np.uint32)
        yield side, edges[:-1], (widths[:, None] * widths[None, :])[:, :, None]


def crop_rgb(rgb, x, y, geometry):
    side, starts, area = geometry
    height, width = rgb.shape[:2]
    left, top = round(x - side / 2), round(y - side / 2)
    right, bottom = left + side, top + side
    crop = rgb[max(top, 0):min(bottom, height), max(left, 0):min(right, width)]
    if crop.shape[:2] != (side, side):
        crop = np.pad(crop, ((max(-top, 0), max(bottom - height, 0)),
                            (max(-left, 0), max(right - width, 0)), (0, 0)))
    col_sums = np.add.reduceat(crop, starts, axis=1, dtype=np.uint32)
    sums = np.add.reduceat(col_sums, starts, axis=0, dtype=np.uint32)
    return ((sums + area // 2) // area).astype(np.uint8).transpose(2, 0, 1)


def inputs(frames, pts, candidates, height):
    geometry = tuple(crop_geometry(height))
    rgb = np.zeros((len(candidates), 3, 2, 3, 32, 32), dtype=np.uint8)
    times = np.zeros((len(candidates), 3, 2), dtype=np.float32)
    for row, candidate in enumerate(candidates):
        center = candidate['native_frame']
        obs = candidate['center_observation']
        for slot, index in enumerate(frame_ids(pts, center)):
            if index is None:
                continue
            times[row, slot] = pts[index] - pts[center], 1
            for scale, kernel in enumerate(geometry):
                rgb[row, slot, scale] = crop_rgb(frames[index], obs['x'], obs['y'], kernel)
    return rgb, times
