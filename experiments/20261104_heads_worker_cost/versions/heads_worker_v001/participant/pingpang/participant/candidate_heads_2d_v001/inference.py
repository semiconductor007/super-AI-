"""Shared center logits and frozen delete decisions; no event localization."""
import numpy as np
from .normalization import transform


def center_logits(model, tensor, kind):
    logits = model(tensor)
    return logits[:, 7, :] if kind == "tcn" else logits


def predict_scores(model, statistics, features, kind):
    import torch
    x = transform(features, statistics, kind)
    model.eval()
    with torch.inference_mode():
        logits = center_logits(model, torch.from_numpy(x), kind)
        scores = torch.softmax(logits, dim=-1).cpu().numpy()
    check_scores(scores, 2 if kind == "tcn" else 3)
    return scores


def check_scores(scores, classes):
    x = np.asarray(scores)
    if x.ndim != 2 or x.shape[1] != classes or not np.isfinite(x).all() or ((x < 0) | (x > 1)).any() or not np.allclose(x.sum(1), 1, atol=1e-6, rtol=1e-6):
        raise ValueError("Invalid class probabilities")
    return x


def deletion_flags(tcn_scores, mlp_scores):
    t, m = check_scores(tcn_scores, 2), check_scores(mlp_scores, 3)
    if len(t) != len(m):
        raise ValueError("Head row counts differ")
    td = t[:, 1] > t[:, 0]
    md = (m[:, 1] > m[:, 0]) & (m[:, 1] > m[:, 2])
    return {"tcn_delete": td, "mlp_delete": md, "joint_delete": td & md}
