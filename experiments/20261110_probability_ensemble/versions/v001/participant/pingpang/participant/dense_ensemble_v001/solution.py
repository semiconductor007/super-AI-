"""CHANNEL154 with one extra source-balanced dense head; all other stages fixed."""
from pathlib import Path

from ..table_guard_v001.channel_solution import Solution as ParentSolution
from ..event_expert_fusion_v001.solution import media_sha256
from .runtime import MeanDenseRuntime


class Solution(ParentSolution):
    def prepare(self, context):
        super().prepare(context)
        root = Path(__file__).resolve().parents[1] / 'weights'
        balanced = root / 'dense_ensemble_v001/source_balanced154.pt'
        statistics = root / 'channel_adaptation_v001/dense/normalization.json'
        self.event_runtime.dense = MeanDenseRuntime(self.event_runtime.dense, balanced, statistics)
        context.info['dense_probability_ensemble'] = dict(
            version='v001', base='CHANNEL_TABLE_FINAL154_V001',
            weights=[0.5, 0.5], additional_dense_sha256=media_sha256(balanced),
            normalization_sha256=media_sha256(statistics),
            combination='arithmetic probability mean before unchanged selection',
            additional_visual_forwards=0, shared_candidate_features=True,
            window_gap_table_unchanged=True)
