"""Explicit candidate entry; the current MASKED_TABLE remains unchanged."""
from ..masked_gap_v001.solution import Solution as ParentSolution
from .runtime import TemporalTableMixin


class Solution(TemporalTableMixin, ParentSolution):
    pass
