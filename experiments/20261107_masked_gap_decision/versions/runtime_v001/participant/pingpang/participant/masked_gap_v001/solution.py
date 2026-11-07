"""Explicit optional gap candidate; the fixed 2D parent remains unchanged."""
from pathlib import Path

from ..dense_context_v001.union_solution import Solution as DenseUnionSolution
from ..event_expert_fusion_v001.solution import media_sha256
from .runtime import Runtime


class Solution(DenseUnionSolution):
    def prepare(self, context):
        super().prepare(context)
        weights = Path(__file__).resolve().parents[1] / "weights/masked_gap_v001/model.json"
        self.event_runtime = Runtime(weights, base=self.event_runtime,
                                     receipt_dir=Path(context.output_dir) / "masked_gap_v001")
        context.info["masked_gap"] = dict(version="v001", decision_mode="dense_context_union_masked_gap",
            model_sha256=media_sha256(weights), release="finish_video", original_2d_events_preserved=True,
            source_gap_origin="diagnostic_native_pts_gap",
            source_gap_rule="delta_seconds > 1.5 * median(native_delta_seconds) + 1e-8",
            nominal_fps_used=False, extra_rgb_decode=False, table_model_loaded=False,
            lifting_model_loaded=False)
