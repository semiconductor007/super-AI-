"""Bounded alternate-corner decoder, preserving all original geometry checks."""
import itertools
import time

import numpy as np
import torch
from scipy.ndimage import maximum_filter

from ..z_auto_v001.reference_decode import decode_reference
from ..z_auto_v001.quality import quality

CORNERS = [0, 1, 4, 5]
MAX_PEAKS = 8
MIN_PEAK = .1
LOCAL_WINDOW = 5


def peak_coordinates(plane):
    maxima = (plane == maximum_filter(plane, size=LOCAL_WINDOW, mode="constant")) & (plane >= MIN_PEAK)
    yy, xx = np.nonzero(maxima)
    # Equal responses use ascending row-major heat-grid index.
    order = np.lexsort((yy*plane.shape[1]+xx, -plane[yy, xx]))[:MAX_PEAKS]
    return [(int(xx[i]), int(yy[i]), float(plane[yy[i], xx[i]])) for i in order]


def decode_with_peak_fallback(heat, decode, width, height):
    original = decode_reference(heat, decode, width, height)
    if original["geometry"]["usable"]:
        return original
    started = time.perf_counter()
    values = heat.numpy()[0]
    hh, ww = values.shape[1:]
    points = np.full((13, 2), np.nan)
    for i in original["decode"]["decoded_point_ids"]:
        points[i] = original["keypoints_xy"][i]
    missing = original["decode"]["skipped_point_ids"]
    if missing:
        points[missing] = decode(heat[:, missing], width, height)[0, :, :2]
    candidates = []
    for c in CORNERS:
        plane = values[c]
        peaks = peak_coordinates(plane)
        if not peaks:
            candidates.append([])
            continue
        padded = np.pad(plane, 2)
        patches = np.stack([padded[y:y+5, x:x+5] for x, y, _ in peaks])
        fitted = decode(torch.from_numpy(patches[:, None]), 5, 5)
        choices = []
        for rank, (x, y, activation) in enumerate(peaks):
            heat_xy = fitted[rank, 0, :2] + [x-2, y-2]
            xy = (heat_xy + .5) * [width/ww, height/hh] - .5
            choices.append(dict(rank=rank+1, activation=activation, xy=xy.tolist()))
        candidates.append(choices)
    visible = np.asarray(original["visibility"], dtype=bool)
    count, accepted, best = 0, 0, None
    for options in itertools.product(*candidates):
        count += 1
        trial = points.copy()
        for c, option in zip(CORNERS, options):
            trial[c] = option["xy"]
        qc = quality(trial, visible, width, height)
        if not qc["usable"]:
            continue
        accepted += 1
        score = sum(np.log(x["activation"]) for x in options)
        if best is None or score > best["score"]:
            best = dict(points=trial, geometry=qc, choices=options, score=float(score))
    # Complete original skipped points for the non-streaming infer() API without
    # changing any original global-maximum estimate or the rejection reason.
    row = dict(original)
    row["keypoints_xy"] = points.tolist()
    row["decode"] = dict(decoded_point_ids=list(range(13)), skipped_point_ids=[],
                         skipped_coordinates="none", original_gaussian_fit=True)
    row["peak_fallback"] = dict(
        version="v001", applied=best is not None, original_reason=original["geometry"]["reason"],
        combinations=count, accepted_combinations=accepted, max_peaks=MAX_PEAKS,
        min_peak=MIN_PEAK, extra_points_unchanged=True, geometry_qc_unchanged=True,
        equal_peak_tie="ascending row-major heat-grid index",
        equal_combo_score_tie="first Cartesian product in fixed corner and peak order",
        elapsed_sec=time.perf_counter()-started)
    if best:
        row["keypoints_xy"] = best["points"].tolist()
        row["geometry"] = best["geometry"]
        row["peak_fallback"].update(
            corner_ids=CORNERS, choices=best["choices"], log_peak_score=best["score"])
    return row


class PeakReferenceAdapter:
    """Wrap an already loaded TableModel; never instantiate another network."""
    def __init__(self, table):
        self.table = table

    @torch.inference_mode()
    def infer_reference(self, rgb):
        height, width = rgb.shape[:2]
        heat = self.table._heat(rgb)
        return decode_with_peak_fallback(heat, self.table.decode, width, height)

    @torch.inference_mode()
    def infer(self, rgb):
        row = self.infer_reference(rgb)
        return (np.asarray(row["keypoints_xy"]),
                np.asarray(row["visibility"], dtype=bool),
                np.asarray(row["raw_peak"]))
