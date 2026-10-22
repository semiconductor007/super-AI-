"""Experimental factorial arm: repaired references followed by frozen DS gate.

Features are rebuilt by the ordinary parent and gate from this run's actual
diagnostics. Never reuse original-reference feature caches for this arm.
"""
from .solution import ThreeClassSolution
from ..z_peak_reference_v001.decoder import PeakReferenceAdapter


class Solution(ThreeClassSolution):
    def prepare(self, context):
        super().prepare(context)
        self.engine.table = PeakReferenceAdapter(self.engine.table)
        context.info.update(z_peak_reference_version="v001",
                            z_peak_reference_qc="unchanged",
                            ds_combined_features="rebuilt_from_current_run")
