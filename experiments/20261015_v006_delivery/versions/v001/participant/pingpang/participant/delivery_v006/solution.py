"""Official-entry adapter with visible-quota-based finish configuration."""
import os
from ..z_auto_v001.solution import Solution as CandidateSolution
from .resources import inspect

class Solution(CandidateSolution):
    def prepare(self, context):
        requested = os.environ.get('Z_AUTO_FINISH_WORKERS')
        if requested not in (None, '8', '16'):
            raise ValueError('Z_AUTO_FINISH_WORKERS must be 8 or 16')
        capacity = inspect()
        available = capacity['recommended_finish_workers']
        selected = min(int(requested), available) if requested is not None else available
        super().prepare(context)
        # reset creates workers later; this changes only the finish bound.
        self.finish_workers = selected
        context.info.update(delivery_version='v006_delivery_v001',
                            delivery_algorithm='frozen v006',
                            delivery_cpu_capacity=capacity,
                            delivery_requested_finish_workers=requested,
                            z_auto_finish_workers=selected,
                            delivery_finish_selection='visible CPU quota; unknown -> 8')
