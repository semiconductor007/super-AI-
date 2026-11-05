"""G1 registration in canonical fit units and native output pixels.

Only geometry is exposed. There is no event, height, table-interior or cooldown
selection here. Historical quality gates are evidence availability gates.
"""
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from .vendor.g1.coordinates import RegistrationCoordinates
from .vendor.g1.lk_registration import LKRegistrationKernel
from .vendor.g1.motion_math import fit_frame
from .vendor.g1.quality import quality as table_quality

ROOT = Path(__file__).resolve().parent
REGISTRATION_WORKERS = 1
CV_THREADS = 1


def motion_config():
    return json.loads((ROOT / "vendor/g1/motion_config.json").read_text(encoding="utf-8"))


def scalar(value):
    if isinstance(value, dict):
        return {k: scalar(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [scalar(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value.item() if isinstance(value, np.generic) else value


def reference_quality(points, visibility, width, height):
    points = np.asarray(points, dtype=float)
    visibility = np.asarray(visibility)
    if points.shape != (13, 2) or visibility.shape != (13,):
        raise ValueError("Table output must contain exactly 13 points and visibility values")
    if not np.isfinite(points).all() or not np.isin(visibility, [0, 1]).all():
        raise ValueError("Nonfinite or invalid table-model output")
    return scalar(table_quality(points, visibility.astype(bool), width, height))


class RegistrationKernel:
    """Frozen G1 SIFT kernel; no Solution or worker-pool construction."""

    def __init__(self, reference_image, reference, table_xy, config, native_size):
        self.reference, self.config = reference, config
        self.coordinates = RegistrationCoordinates(*native_size)
        corners = self.coordinates.canonical_points(table_xy)[[0, 1, 4, 5]]
        self.centroid = corners.mean(0)
        lo = np.maximum(corners.min(0) - [250, 180], [0, 100])
        hi = np.minimum(corners.max(0) + [250, 180], [1920, 980])
        self.mask = np.zeros((540, 960), np.uint8)
        a, b = np.floor(lo / 2).astype(int), np.ceil(hi / 2).astype(int)
        self.mask[a[1]:b[1], a[0]:b[0]] = 255
        self.kp, self.des = self.sift().detectAndCompute(reference_image, self.mask)

    @staticmethod
    def sift():
        return cv2.SIFT_create(nfeatures=2500, contrastThreshold=.02,
                               edgeThreshold=10, sigma=1.6)

    def one(self, frame_id, image):
        cv2.setRNGSeed(self.config["seed"] + frame_id)
        if frame_id == self.reference:
            row = dict(status="accepted", reason="reference_identity",
                       H_source_to_reference=np.eye(3).tolist())
        else:
            kp, des = self.sift().detectAndCompute(image, self.mask)
            row = fit_frame(kp, des, self.kp, self.des, self.centroid,
                            self.config, cv2.BFMatcher(cv2.NORM_L2))
        row.pop("validation_matches", None)
        return dict(frame_id=frame_id, **scalar(self.coordinates.native_record(row)))


def register_frames(grays, reference, table_xy, width, height, frame_ids, *, workers=REGISTRATION_WORKERS):
    """Unchanged per-frame kernel, with one or two bounded scheduling workers."""
    if type(workers) is not int or workers not in (1, 2):
        raise ValueError("Registration workers must be explicitly one or two")
    # OpenCV's thread setting is process-wide and must precede worker creation.
    cv2.setNumThreads(CV_THREADS)
    frames = sorted(set(frame_ids) | {reference})
    if any(frame_id not in grays for frame_id in frames):
        raise ValueError("Missing requested grayscale source")
    if any(grays[f].shape != (540, 960) or grays[f].dtype != np.uint8 for f in frames):
        raise ValueError("Registration images must use the G1 960x540 uint8 grid")
    kernel = LKRegistrationKernel(
        RegistrationKernel(grays[reference], reference, table_xy,
                           motion_config(), (width, height)), grays[reference])
    def one(frame_id):
        row = scalar(kernel.one(frame_id, grays[frame_id]))
        # Frozen LK code catches cv2.error before its SIFT fallback. Preserve
        # that source, but do not accept OOM/assertion/execution faults as
        # ordinary missing geometry even when the later SIFT attempt succeeds.
        if row.get("lk_diagnostics", {}).get("lk_reason") == "lk_opencv_error":
            raise RuntimeError(f"LK OpenCV execution failure at native frame {frame_id}")
        contract = row.get("coordinate_contract", {})
        if (contract.get("native_size") != [width, height] or
                contract.get("matrix_space") != "native_pixels"):
            raise ValueError("Registration coordinate identity mismatch")
        matrix = row.get("H_source_to_reference")
        if matrix is not None:
            matrix = np.asarray(matrix, dtype=float)
            if (matrix.shape != (3, 3) or not np.isfinite(matrix).all() or
                    not np.array_equal(matrix[2], [0., 0., 1.])):
                raise ValueError("Invalid native affine output")
        return row

    if workers == 1:
        return [one(frame_id) for frame_id in frames]
    # Reference descriptors/points and input images are read-only. Each call
    # owns its LK outputs, fallback detector/matcher, and per-thread RNG seed.
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="spatial_registration") as pool:
        return list(pool.map(one, frames))
