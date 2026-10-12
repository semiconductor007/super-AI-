"""Explicit E01b entry; inherits all original event rules and model loading."""
from __future__ import annotations

from core.types import RunContext

from .ball_detector_e01b import BallDetectorE01b
from .solution import Solution as BaselineSolution


class Solution(BaselineSolution):
    def prepare(self, context: RunContext) -> None:
        super().prepare(context)
        loaded = self.det
        self.det = BallDetectorE01b(loaded._infer, loaded.onnx_path)
        context.info["experiment"] = "E01b_selected_region_peak_window_5x5"
