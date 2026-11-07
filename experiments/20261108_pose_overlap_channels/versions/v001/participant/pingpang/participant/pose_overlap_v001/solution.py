"""Prefetch only; visual model and event decisions remain on the caller thread."""
from ..pose_decode_v001.solution import Solution as ParentSolution
from .reader import candidate_frames


class Solution(ParentSolution):
    def prepare(self, context):
        super().prepare(context)
        self.event_runtime.frame_reader = candidate_frames
        context.info["pose_overlap"] = dict(version="v001", queue_capacity=1,
            application_rgb_frames_bound=3, decode_owner="worker", visual_owner="main",
            thread_type="FRAME", thread_count=4, full_video_rgb_cache=False,
            decode_rgb_seconds_semantics="producer_work_seconds_not_wall")
