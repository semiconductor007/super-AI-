"""Explicit experimental entry; the official and masked-gap defaults are intact."""
from pathlib import Path
import time

from ..masked_gap_v001.solution import Solution as ParentSolution
from ..event_expert_fusion_v001.solution import media_sha256
from .head import PoseHead
from .runtime import Runtime
from .visual import PoseModel, POSE_SHA256


class Solution(ParentSolution):
    def prepare(self, context):
        super().prepare(context)
        tick = time.perf_counter()
        weights = Path(__file__).resolve().parents[1] / "weights"
        head_path = weights / "pose_gap_v001/head.json"
        visual_path = weights / "public/keypointrcnn_resnet50_fpn_coco-fc266e95.pth"
        head = PoseHead(head_path)
        visual = PoseModel(visual_path, device="cuda:0")
        self.event_runtime = Runtime(self.event_runtime, head, visual, self,
                                     Path(context.output_dir) / "pose_gap_v001")
        context.info["pose_gap"] = dict(version="v001", decision_mode="dense_gap_then_pose_originals",
            head_sha256=media_sha256(head_path), pose_sha256=POSE_SHA256,
            rejection="valid same-frame pose and p_racket_hit > 0.5",
            gap_events_untouched=True, readmission=False, summary44_reused=True,
            additional_rgb_decode=True, pose_device="cuda:0", pose_batch_size=1,
            pose_prepare_seconds=time.perf_counter()-tick, release="finish_video")
