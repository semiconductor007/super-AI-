"""Average aligned class probabilities before any event selection."""
import numpy as np

from ..dense_context_v001.runtime import Runtime as DenseRuntime


class MeanDenseRuntime:
    def __init__(self, original, balanced_weights, statistics):
        self.original = original
        self.balanced = DenseRuntime(balanced_weights, statistics,
            minimum_separation_seconds=original.minimum_separation_seconds)
        if self.original.statistics != self.balanced.statistics:
            raise ValueError("Ensemble members require the frozen shared normalization")

    def probabilities(self, sequence, summary, windows):
        first = self.original.probabilities(sequence, summary, windows)
        second = self.balanced.probabilities(sequence, summary, windows)
        return 0.5 * (first.astype(np.float64) + second.astype(np.float64))
