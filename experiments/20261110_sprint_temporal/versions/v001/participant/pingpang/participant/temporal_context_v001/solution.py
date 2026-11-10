"""Explicit optional CHANNEL_TABLE entry with a frozen temporal-context head."""
import hashlib
from pathlib import Path

from participant.table_guard_v001.channel_solution import Solution as ParentSolution
from .runtime import Runtime


class Solution(ParentSolution):
    def prepare(self, context):
        super().prepare(context)
        weights = Path(__file__).resolve().parents[1] / 'weights'
        head_path = weights / 'temporal_context_v001/model.pt'
        base_path = weights / 'channel_adaptation_v001/dense/model.pt'
        self.event_runtime.dense = Runtime(self.event_runtime.dense, head_path, base_path)
        context.info['temporal_context'] = dict(version='v001', kind=self.event_runtime.dense.kind,
            head_sha256=hashlib.sha256(head_path.read_bytes()).hexdigest(),
            encoder_sha256=hashlib.sha256(base_path.read_bytes()).hexdigest(),
            extra_visual_forwards=0, candidate_membership_unchanged=True,
            downstream_window_gap_table_unchanged=True)
