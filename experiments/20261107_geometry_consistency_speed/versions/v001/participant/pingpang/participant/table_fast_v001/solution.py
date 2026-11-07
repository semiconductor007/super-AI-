"""Same 11/06 streaming events and lifecycle, using fast table CPU operations."""
import os
from pathlib import Path

from ..dense_context_v001.union_solution import Solution as DenseUnionSolution
from ..streaming_3d_v001.solution import Solution as StreamingSolution


class Solution(StreamingSolution):
    mode = "table_fast"

    def prepare(self, context):
        # Parent's prepare has a local model import, so explicitly reproduce only
        # that short constructor wiring. Every reset/process/finish is inherited.
        DenseUnionSolution.prepare(self, context)
        import cv2
        from .models import PublicModels
        weights = Path(__file__).resolve().parents[1] / "weights/public"
        self.spatial_models = PublicModels(table_weights=weights / "table_keypoints_b2.pt",
            lifting_weights=weights / "uplifting_ours.pt", device="cuda:0", batch_size=16)
        self.registration_workers = int(os.environ.get("STREAM3D_WORKERS", "16"))
        if not 1 <= self.registration_workers <= 16:
            raise ValueError("STREAM3D_WORKERS must be between 1 and 16")
        cv2.setNumThreads(1)
        self.spatial_stream = None
        parent_info = context.info.pop("dense_context_union")
        context.info[self.mode] = dict(parent_info, decision_mode=self.mode,
            table_model_loaded=True, lifting_model_loaded=True,
            public_models=self.spatial_models.receipt(),
            registration_workers=self.registration_workers, reference_policy="repair",
            spatial_rgb="Official RGB frame at its native index; shared with 2D",
            spatial_redecode=False, pts_index_decode="Unchanged parent native-time indexing",
            fusion="Selected 2D plus reliable independent 3D; final 80ms conflict selection",
            implementation_source="20261106 streaming_3d with table_fast_v001 CPU operations")
