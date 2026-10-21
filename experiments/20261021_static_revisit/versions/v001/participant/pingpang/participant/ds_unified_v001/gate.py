"""One frozen deletion policy at a time; no training, labels or path search."""
import hashlib
from pathlib import Path

import numpy as np

from ..contact_pair_v001.features import NAMES

WEIGHTS = {
    "threeclass": ("contact_fallback_v001.npz",
                   "2daa474f955be4fcf24b2655dd44fbeb68e5b7d520163fc0aa71ad85ab04be4e"),
    "binary": ("existence_gate_v001.npz",
               "8bf13bf176b82aa09b3d1feca87082b2c65338693119caf15bab88132df55642"),
}


class Gate:
    def __init__(self, policy="threeclass"):
        if policy not in ("threeclass", "binary", "and"):
            raise ValueError("Unknown frozen policy")
        self.policy = policy
        name, digest = WEIGHTS["binary" if policy == "and" else policy]
        path = Path(__file__).resolve().parent.parent / "weights" / name
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if self.sha256 != digest:
            raise ValueError("Frozen DS weight mismatch")
        with np.load(path, allow_pickle=False) as archive:
            self.arrays = {k: archive[k].copy() for k in archive.files}
        a = self.arrays
        if policy == "threeclass":
            if list(a["classes"]) != ["landing", "racket_hit", "background"]:
                raise ValueError("Class order mismatch")
            if list(a["rule"]) != ["keep unless (z_known==0 and P(hit)>P(landing))"]:
                raise ValueError("Frozen rule mismatch")
        elif list(a["features"]) != NAMES or float(a["threshold"]) != -0.764:
            raise ValueError("Existence feature or threshold mismatch")
        if a["mu"].shape != (30,) or a["sd"].shape != (30,):
            raise ValueError("Normalization shape mismatch")
        if not np.isfinite(a["sd"]).all() or not (a["sd"] > 0).all():
            raise ValueError("Invalid normalization")
        self.z_index = NAMES.index("z_known")

    def evaluate(self, features, conditional_landing=None):
        """One NumPy forward over the unchanged complete feature timeline."""
        features = np.asarray(features)
        if features.ndim != 2 or features.shape[1] != len(NAMES):
            raise ValueError("Expected (frames,30) features")
        n = len(features)
        if not n:
            return np.zeros(0, bool), np.empty((0, 3) if self.policy == "threeclass" else (0,))
        if not np.isfinite(features).all():
            raise ValueError("Non-finite features")
        a = self.arrays
        x = (features.astype(np.float64) - a["mu"]) / a["sd"]
        h = np.maximum(x @ a["W1"].T + a["b1"], 0.)
        second = h @ a["W2"].T + a["b2"]
        if self.policy == "threeclass":
            logits = second - second.max(axis=1, keepdims=True)
            e = np.exp(logits)
            values = e / e.sum(axis=1, keepdims=True)
            delete = (features[:, self.z_index] <= 0) & (values[:, 1] > values[:, 0])
        else:
            values = (np.maximum(second, 0.) @ a["W3"].T + a["b3"])[:, 0]
            delete = values < -0.764
            if self.policy == "and":
                conditional_landing = np.asarray(conditional_landing)
                if conditional_landing.shape != (n,) or not np.isfinite(conditional_landing).all():
                    raise ValueError("AND requires original TCN scores on the same timeline")
                delete &= conditional_landing <= 0.10
        if not np.isfinite(values).all():
            raise ValueError("Non-finite DS output")
        return delete, values

    def apply(self, features, parents, conditional_landing=None):
        """Preserve complete event dictionaries, order and exact coordinates."""
        if not parents:
            return [], dict(decisions=[], deleted=[], cpu_mlp_calls=0, cpu_mlp_frames=0)
        frames = [p["frame_id"] for p in parents]
        if any(not isinstance(f, (int, np.integer)) or f < 0 or f >= len(features) for f in frames):
            raise ValueError("Parent event outside feature timeline")
        delete, values = self.evaluate(features, conditional_landing)
        rows = []
        for p in parents:
            f = p["frame_id"]
            r = dict(p, deleted=bool(delete[f]), z_known=bool(features[f, self.z_index] > 0))
            if self.policy == "threeclass":
                r.update(p_landing=float(values[f, 0]), p_racket_hit=float(values[f, 1]),
                         p_background=float(values[f, 2]))
            else:
                r["existence_logit"] = float(values[f])
                if self.policy == "and":
                    r["conditional_landing"] = float(conditional_landing[f])
            rows.append(r)
        final = [dict(p) for p, row in zip(parents, rows) if not row["deleted"]]
        return final, dict(decisions=rows, deleted=[r for r in rows if r["deleted"]],
                          cpu_mlp_calls=1, cpu_mlp_frames=len(features))
