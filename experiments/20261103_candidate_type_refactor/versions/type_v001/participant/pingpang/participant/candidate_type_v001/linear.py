"""Deterministic float64 candidate classifier; all fit inputs are training-only.

fit(X, y, config=None) returns (JSON-compatible model, JSON-compatible diagnostics).
predict_scores(model, X) returns N x 3 scores in CLASSES order. Scores are not
calibrated event probabilities. This module performs no file or dataset access.
"""
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np


CLASSES = ("table_contact", "racket_hit", "background")
NUMERICAL_VERSION = "float64_softmax_adam_train_only_v001"
MODEL_SCHEMA = "candidate_type_linear_v001"
STANDARDIZATION_MINIMUM_STD = 1e-6
CONFIG = MappingProxyType({
    "type": "multinomial_linear_softmax",
    "dtype": "float64",
    "feature_standardization": "per-feature train-fold mean/std; std<1e-6 becomes1; no fitting to held-out family",
    "class_weights": "inverse class count, equal total weight per class, calculated from training fold only",
    "initial_weights": "all zero; deterministic, no stochastic seed search",
    "optimizer": "full_batch_adam",
    "steps": 400,
    "learning_rate": 0.03,
    "beta1": 0.9,
    "beta2": 0.999,
    "epsilon": 1e-8,
    "l2_weights_only": 0.01,
    "checkpoint": "fixed final step400; no epoch selection",
    "decision": "Delete an eligible parent event only if max(hit_score,background_score)-table_score > 1e-9; otherwise retain",
    "scores_are_calibrated_event_probabilities": False,
})


def _configuration(config):
    if config is not None:
        if not isinstance(config, Mapping):
            raise ValueError("config must be a mapping of fixed protocol values")
        for key, value in config.items():
            if key not in CONFIG:
                raise ValueError("Unknown configuration key: " + str(key))
            expected = CONFIG[key]
            if type(value) is not type(expected) or value != expected:
                raise ValueError("This numerical version fixes configuration key: " + key)
    return dict(CONFIG)


def _matrix(value, name, *, allow_empty=False):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(name + " must be a rectangular numeric matrix") from exc
    if array.ndim != 2 or array.shape[1] == 0 or (not allow_empty and array.shape[0] == 0):
        raise ValueError(name + " must have shape (N, D) with D>0 and training N>0")
    if array.dtype.kind not in "iuf":
        raise ValueError(name + " must contain real numeric values, not booleans or objects")
    with np.errstate(over="raise", invalid="raise"):
        try:
            result = array.astype(np.float64, copy=True)
        except (FloatingPointError, TypeError, ValueError) as exc:
            raise ValueError(name + " cannot be represented as float64") from exc
    if not np.isfinite(result).all():
        raise ValueError(name + " must be finite")
    return result


def _targets(y, n):
    array = np.asarray(y)
    if array.ndim != 1 or len(array) != n or array.dtype.kind not in "iu":
        raise ValueError("y must be a length-N integer vector using labels 0, 1, 2")
    if not np.isin(array, (0, 1, 2)).all():
        raise ValueError("y contains an excluded or invalid label")
    targets = array.astype(np.int64, copy=True)
    counts = np.bincount(targets, minlength=3)
    if np.any(counts == 0):
        raise ValueError("All three classes must occur in this training fold")
    return targets, counts


def _softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    normalizer = exponentials.sum(axis=1, keepdims=True)
    return exponentials / normalizer, shifted - np.log(normalizer)


def _loss_and_gradient(z, targets, sample_weight, weights, bias, l2):
    """Weighted mean CE + 0.5*l2*||W||^2; b is never regularized.

    The private objective is also the numerical-gradient check surface. Inputs
    here have already been validated by fit; no train/validation split is made.
    """
    scores, log_scores = _softmax(z @ weights + bias)
    rows = np.arange(len(targets))
    normalized_weight = sample_weight / sample_weight.sum()
    data_loss = -np.dot(normalized_weight, log_scores[rows, targets])
    objective = data_loss + 0.5 * l2 * np.sum(weights * weights)
    error = scores.copy()
    error[rows, targets] -= 1.0
    error *= normalized_weight[:, None]
    gradient_weights = z.T @ error + l2 * weights
    gradient_bias = error.sum(axis=0)
    return float(objective), gradient_weights, gradient_bias


def fit(X, y, config=None):
    """Fit only the supplied training rows, using exactly 400 full-batch steps.

    Callers own eligibility and group exclusion before this function is called.
    There is intentionally no validation input, file path, callback, random seed,
    stopping rule or checkpoint selector in this interface.
    """
    effective = _configuration(config)
    x = _matrix(X, "X")
    targets, counts = _targets(y, len(x))
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            mean = x.mean(axis=0, dtype=np.float64)
            scale = x.std(axis=0, ddof=0, dtype=np.float64)
            constant = scale < STANDARDIZATION_MINIMUM_STD
            scale[constant] = 1.0
            z = (x - mean) / scale
            class_weight = len(x) / (3.0 * counts.astype(np.float64))
            sample_weight = class_weight[targets]
            weights = np.zeros((x.shape[1], 3), dtype=np.float64)
            bias = np.zeros(3, dtype=np.float64)
            mw, vw = np.zeros_like(weights), np.zeros_like(weights)
            mb, vb = np.zeros_like(bias), np.zeros_like(bias)
            beta1, beta2 = effective["beta1"], effective["beta2"]
            initial_loss = _loss_and_gradient(z, targets, sample_weight, weights, bias,
                                              effective["l2_weights_only"])[0]
            for step in range(1, effective["steps"] + 1):
                _, gw, gb = _loss_and_gradient(z, targets, sample_weight, weights, bias,
                                               effective["l2_weights_only"])
                mw = beta1 * mw + (1.0 - beta1) * gw
                vw = beta2 * vw + (1.0 - beta2) * (gw * gw)
                mb = beta1 * mb + (1.0 - beta1) * gb
                vb = beta2 * vb + (1.0 - beta2) * (gb * gb)
                correction1, correction2 = 1.0 - beta1 ** step, 1.0 - beta2 ** step
                weights -= effective["learning_rate"] * (mw / correction1) / (
                    np.sqrt(vw / correction2) + effective["epsilon"])
                bias -= effective["learning_rate"] * (mb / correction1) / (
                    np.sqrt(vb / correction2) + effective["epsilon"])
            final_loss, gw, gb = _loss_and_gradient(z, targets, sample_weight, weights, bias,
                                                   effective["l2_weights_only"])
    except FloatingPointError as exc:
        raise ValueError("Training arithmetic cannot be represented as finite float64") from exc
    if not all(np.isfinite(a).all() for a in (mean, scale, weights, bias, gw, gb)) or not np.isfinite(final_loss):
        raise ValueError("Training produced a non-finite model")
    model = {
        "schema": MODEL_SCHEMA,
        "numerical_version": NUMERICAL_VERSION,
        "dtype": "float64",
        "classes": list(CLASSES),
        "feature_count": int(x.shape[1]),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "weights": weights.tolist(),
        "bias": bias.tolist(),
        "training_sample_count": int(len(x)),
        "training_class_counts": counts.tolist(),
        "training_class_weights": class_weight.tolist(),
        "normalization_ddof": 0,
        "normalization_minimum_std": STANDARDIZATION_MINIMUM_STD,
        "completed_steps": effective["steps"],
        "config": effective,
    }
    diagnostics = {
        "numerical_version": NUMERICAL_VERSION,
        "training_sample_count": int(len(x)),
        "training_class_counts": counts.tolist(),
        "completed_steps": effective["steps"],
        "constant_or_small_std_feature_count": int(constant.sum()),
        "initial_training_objective": float(initial_loss),
        "final_training_objective": float(final_loss),
        "final_gradient_l2_norm": float(np.sqrt(np.sum(gw * gw) + np.sum(gb * gb))),
        "objective": "weighted_mean_cross_entropy + 0.5*l2_weights_only*sum(W**2)",
        "checkpoint": "fixed_final_step",
        "validation_samples_accessed": 0,
        "scores_are_calibrated_event_probabilities": False,
    }
    return model, diagnostics


def _parameters(model):
    if not isinstance(model, Mapping):
        raise ValueError("model must be a mapping")
    if (model.get("schema") != MODEL_SCHEMA or model.get("numerical_version") != NUMERICAL_VERSION
            or model.get("classes") != list(CLASSES) or model.get("dtype") != "float64"):
        raise ValueError("Model schema, numerical version, dtype or classes mismatch")
    d = model.get("feature_count")
    if type(d) is not int or d <= 0:
        raise ValueError("Invalid model feature_count")
    parameters = []
    for key, shape in (("mean", (d,)), ("scale", (d,)), ("weights", (d, 3)), ("bias", (3,))):
        try:
            value = np.asarray(model[key])
            if value.dtype.kind not in "iuf" or value.shape != shape:
                raise ValueError("Invalid model parameter: " + key)
            value = value.astype(np.float64, copy=True)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid model parameter: " + key) from exc
        if not np.isfinite(value).all():
            raise ValueError("Non-finite model parameter: " + key)
        parameters.append(value)
    if np.any(parameters[1] <= 0.0):
        raise ValueError("Model scale must be strictly positive")
    return parameters


def predict_scores(model, X):
    """Apply saved train-only normalization and stable softmax; never refit it.

    Invalid inputs raise ValueError. The runtime adapter must retain parent
    events when context or numeric validation fails, rather than delete them.
    """
    mean, scale, weights, bias = _parameters(model)
    x = _matrix(X, "X", allow_empty=True)
    if x.shape[1] != len(mean):
        raise ValueError("Prediction feature count does not match the model")
    if len(x) == 0:
        return np.empty((0, 3), dtype=np.float64)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            scores, _ = _softmax(((x - mean) / scale) @ weights + bias)
    except FloatingPointError as exc:
        raise ValueError("Prediction arithmetic cannot be represented as finite float64") from exc
    if not np.isfinite(scores).all():
        raise ValueError("Prediction produced non-finite scores")
    return scores
