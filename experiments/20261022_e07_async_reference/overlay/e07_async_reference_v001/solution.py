"""Same frozen three-class candidate; only table-reference scheduling differs."""
from ..ds_unified_v001.solution import ThreeClassSolution
from .streaming import AsyncVideoPipeline


class Solution(ThreeClassSolution):
    def prepare(self, context):
        super().prepare(context)
        context.info.update(e07_version="async_reference_v001", e07_max_pending=1,
                            e07_parent="participant.ds_unified_v001.solution:ThreeClassSolution")

    def reset(self, meta):
        super().reset(meta)
        self.pipeline.close()
        self.pipeline = AsyncVideoPipeline(self.engine.table, meta, self.engine.config,
                                           self.engine.workers, self.actual_fps is not None)
