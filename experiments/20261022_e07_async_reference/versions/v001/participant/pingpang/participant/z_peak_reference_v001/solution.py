"""Explicit experimental entry; all parent weights and other stages retained."""
from ..contact_position_v001.solution import Solution as Parent
from .decoder import PeakReferenceAdapter


class Solution(Parent):
    def prepare(self, context):
        super().prepare(context)
        self.engine.table = PeakReferenceAdapter(self.engine.table)
        context.info.update(
            z_peak_reference_version="v001",
            z_peak_reference_scope="failed reference frames, at most 8 corner peaks",
            z_peak_reference_qc="unchanged all-point geometry QC",
            z_peak_reference_extra_model_forwards=0)
