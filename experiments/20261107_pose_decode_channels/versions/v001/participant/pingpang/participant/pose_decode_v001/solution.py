"""Only replace the parent's native RGB reader; retain its weights and decisions."""
from ..pose_gap_v001.solution import Solution as ParentSolution
from .reader import candidate_frames


class Solution(ParentSolution):
    def prepare(self, context):
        super().prepare(context)
        self.event_runtime.frame_reader = candidate_frames
        context.info["pose_decode"] = dict(version="v001", thread_type="FRAME", thread_count=4,
            reader="native_sequential_target_rgb", full_video_rgb_cache=False)
