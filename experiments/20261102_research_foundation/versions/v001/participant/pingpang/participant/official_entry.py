"""Explicit official event rules + official detector; backend chosen in prepare."""
from .official_reference import Solution as OriginalSolution
from .runtime_backend import prepare_detector


class Solution(OriginalSolution):
    def prepare(self, context):
        prepare_detector(self, context)
