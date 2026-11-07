"""Complete MASKED chain followed by the unchanged E06 post gate."""
from ..masked_gap_v001.solution import Solution as ParentSolution
from .runtime import TableGuardMixin


class Solution(TableGuardMixin, ParentSolution):
    table_parent = "masked_gap_v001"
