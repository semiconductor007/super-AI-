"""Fold-local context statistics; missing values never enter fitted moments."""
import numpy as np
from .features import FEATURE_NAMES, SOURCE_NAMES

CONTEXT_NAMES = tuple(FEATURE_NAMES) + tuple(SOURCE_NAMES)
BINARY_NAMES = ("reference_available", "reference_repaired", "registration_available",
                "model_computed", "model_window_has_large_gap") + tuple(SOURCE_NAMES)
BINARY = tuple(CONTEXT_NAMES.index(n) for n in BINARY_NAMES)


def validate(values, masks):
    x, m = np.asarray(values, dtype=np.float64), np.asarray(masks, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != len(CONTEXT_NAMES) or m.shape != x.shape:
        raise ValueError("Expected matching N x 28 context values and masks")
    if not np.isfinite(x).all() or not np.isin(m, (0., 1.)).all():
        raise ValueError("Context must be finite with binary availability masks")
    for ch in BINARY:
        if not np.isin(x[m[:, ch] == 1, ch], (0., 1.)).all():
            raise ValueError("Observed status/source fields must be binary")
    return x, m


def fit_statistics(training_values, training_masks):
    x, mask = validate(training_values, training_masks)
    if not len(x):
        raise ValueError("Context statistics need training rows")
    mean, scale = np.zeros(x.shape[1]), np.ones(x.shape[1])
    counts = mask.sum(axis=0).astype(np.int64)
    for ch in range(x.shape[1]):
        if ch in BINARY or not counts[ch]:
            continue
        observed = x[mask[:, ch] == 1, ch]
        mean[ch] = observed.mean(dtype=np.float64)
        std = observed.std(ddof=0, dtype=np.float64)
        scale[ch] = std if std >= 1e-6 else 1.
    return dict(schema="spatial_context_normalization.v1", context_names=list(CONTEXT_NAMES),
                binary_names=list(BINARY_NAMES), mean=mean.tolist(), scale=scale.tolist(),
                valid_counts=counts.tolist(), training_rows=len(x), ddof=0, std_floor=1e-6)


def transform(values, masks, statistics):
    x, mask = validate(values, masks)
    if (statistics["context_names"] != list(CONTEXT_NAMES) or
            statistics["binary_names"] != list(BINARY_NAMES)):
        raise ValueError("Context column order differs from fitted statistics")
    mean, scale = np.asarray(statistics["mean"]), np.asarray(statistics["scale"])
    if (mean.shape != (28,) or scale.shape != (28,) or not np.isfinite(mean).all() or
            not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("Invalid context normalization statistics")
    normalized = np.where(mask == 1, (x - mean) / scale, 0.)
    # Keep explicit masks: a valid normalized zero differs from unavailable.
    result = np.concatenate((normalized, mask), axis=1).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Context normalization overflowed float32")
    return result
