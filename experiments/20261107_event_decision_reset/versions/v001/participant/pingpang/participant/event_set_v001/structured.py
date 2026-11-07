"""Log-partitions and event marginals on a fixed native-time exclusion graph.

Selecting row i advances to next_indices[i]; skipping advances by one row.
For constrained sets, labels >= 0 identify required, time-ordered event bags,
-1 leaves an event unknown, and -2 prohibits an event. Each required bag must
occur exactly once. Unknown rows are marginalized rather than labelled negative.
"""
from __future__ import annotations

import numpy as np
import torch


def _inputs(scores, next_indices, labels, required_count):
    scores = np.asarray(scores, dtype=np.float64)
    successors = np.asarray(next_indices)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected finite one-dimensional event scores")
    n = len(scores)
    if successors.shape != (n,) or successors.dtype.kind not in "iu":
        raise ValueError("Expected one integer successor per event score")
    successors = successors.astype(np.int64, copy=False)
    if np.any(successors <= np.arange(n)) or np.any(successors > n):
        raise ValueError("Successors must advance within [i + 1, n]")
    if isinstance(required_count, bool) or not isinstance(required_count, (int, np.integer)) or required_count < 0:
        raise ValueError("Expected a nonnegative required event count")
    count = int(required_count)
    if labels is None:
        if count:
            raise ValueError("An unconstrained partition cannot require event bags")
        labels = np.full(n, -1, dtype=np.int64)
    else:
        labels = np.asarray(labels)
        if labels.shape != (n,) or labels.dtype.kind not in "iu":
            raise ValueError("Expected one integer constraint label per score")
        labels = labels.astype(np.int64, copy=False)
        if np.any(labels < -2) or np.any(labels >= count):
            raise ValueError("Constraint labels must be -2, -1, or a required bag ordinal")
        positive = labels[labels >= 0]
        if np.any(np.diff(positive) < 0):
            raise ValueError("Required bags must be ordered and non-overlapping")
    return scores, successors, labels, count


def partition(scores_numpy, next_indices_numpy, labels_numpy=None, required_count=0):
    """Return (log Z, per-row selection probabilities), computed in float64.

    The all-set case uses one state. The constrained case has count + 1 states;
    state k means bags [0, k) have already been selected. Complexity is O(n *
    (count + 1)) time and memory. An infeasible required set raises ValueError.
    """
    scores, successors, labels, count = _inputs(
        scores_numpy, next_indices_numpy, labels_numpy, required_count)
    n = len(scores)
    forward = np.full((n + 1, count + 1), -np.inf, dtype=np.float64)
    forward[0, 0] = 0.
    for i in range(n):
        forward[i + 1] = np.logaddexp(forward[i + 1], forward[i])
        target = successors[i]
        label = labels[i]
        if label == -1:
            forward[target] = np.logaddexp(forward[target], forward[i] + scores[i])
        elif label >= 0:
            forward[target, label + 1] = np.logaddexp(
                forward[target, label + 1], forward[i, label] + scores[i])
    log_z = float(forward[n, count])
    if not np.isfinite(log_z):
        raise ValueError("No feasible event set satisfies every required bag exactly once")

    backward = np.full_like(forward, -np.inf)
    backward[n, count] = 0.
    for i in range(n - 1, -1, -1):
        backward[i] = backward[i + 1]
        target = successors[i]
        label = labels[i]
        if label == -1:
            backward[i] = np.logaddexp(backward[i], scores[i] + backward[target])
        elif label >= 0:
            backward[i, label] = np.logaddexp(
                backward[i, label], scores[i] + backward[target, label + 1])

    marginals = np.zeros(n, dtype=np.float64)
    for i in range(n):
        target = successors[i]
        label = labels[i]
        if label == -1:
            log_mass = np.logaddexp.reduce(forward[i] + scores[i] + backward[target])
        elif label >= 0:
            log_mass = forward[i, label] + scores[i] + backward[target, label + 1]
        else:
            continue
        marginals[i] = np.exp(log_mass - log_z)
    return log_z, marginals


class _SetNLL(torch.autograd.Function):
    @staticmethod
    def forward(ctx, scores, next_indices, labels, required_count):
        if scores.device.type != "cpu" or not scores.is_floating_point():
            raise ValueError("The event-set prototype expects CPU floating-point scores")
        values = scores.detach().to(dtype=torch.float64).numpy()
        all_z, all_marginals = partition(values, next_indices)
        required_z, required_marginals = partition(values, next_indices, labels, required_count)
        gradient = torch.as_tensor(all_marginals - required_marginals,
                                   dtype=scores.dtype, device=scores.device)
        ctx.save_for_backward(gradient)
        return scores.new_tensor(all_z - required_z)

    @staticmethod
    def backward(ctx, grad_output):
        (gradient,) = ctx.saved_tensors
        return grad_output * gradient, None, None, None


def set_nll(scores, next_indices, labels, required_count):
    """First-order Torch loss; gradients are all-set minus legal-set marginals."""
    return _SetNLL.apply(scores, next_indices, labels, required_count)


def map_decode(scores_numpy, next_indices_numpy):
    """Return the maximum-score event indices; exact ties prefer skipping."""
    scores, successors, _, _ = _inputs(scores_numpy, next_indices_numpy, None, 0)
    n = len(scores)
    best = np.zeros(n + 1, dtype=np.float64)
    take = np.zeros(n, dtype=bool)
    for i in range(n - 1, -1, -1):
        selected = scores[i] + best[successors[i]]
        take[i] = selected > best[i + 1]
        best[i] = selected if take[i] else best[i + 1]
    chosen, i = [], 0
    while i < n:
        if take[i]:
            chosen.append(i)
            i = int(successors[i])
        else:
            i += 1
    return chosen
