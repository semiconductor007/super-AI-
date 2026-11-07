"""The previously measured COCO_V1 pose model and native candidate RGB reader."""
from pathlib import Path
import time

import numpy as np

POSE_SHA256 = "fc266e953d2b302cdcbb9ae66f71f6b0d4649928bf02dc573961e361e4918926"
CONSTRUCTOR_DEFAULTS = dict(
    min_size=None, max_size=1333, image_mean=None, image_std=None,
    rpn_anchor_generator=None, rpn_head=None,
    rpn_pre_nms_top_n_train=2000, rpn_pre_nms_top_n_test=1000,
    rpn_post_nms_top_n_train=2000, rpn_post_nms_top_n_test=1000,
    rpn_nms_thresh=.7, rpn_fg_iou_thresh=.7, rpn_bg_iou_thresh=.3,
    rpn_batch_size_per_image=256, rpn_positive_fraction=.5, rpn_score_thresh=0.,
    box_roi_pool=None, box_head=None, box_predictor=None,
    box_score_thresh=.05, box_nms_thresh=.5, box_detections_per_img=100,
    box_fg_iou_thresh=.5, box_bg_iou_thresh=.5,
    box_batch_size_per_image=512, box_positive_fraction=.25, bbox_reg_weights=None,
    keypoint_roi_pool=None, keypoint_head=None, keypoint_predictor=None)


def candidate_frames(path, video, wanted, metrics):
    """One sequential decode; only target frames become RGB, no full RGB cache."""
    import av
    wanted = set(wanted)
    if not wanted:
        return
    if min(wanted) < 0 or max(wanted) >= video["frame_count"]:
        raise ValueError("Pose frame outside native video")
    seen = set()
    tick = time.perf_counter()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for frame_id, frame in enumerate(container.decode(stream)):
            metrics["decoded_frames"] += 1
            if (frame_id >= video["frame_count"] or frame.pts is None or frame.time_base is None
                    or frame.is_corrupt or abs(float(frame.pts * frame.time_base)
                        - video["pts_seconds"][frame_id]) > 1e-9):
                raise ValueError("Pose/native timestamp mismatch")
            if (frame.width, frame.height) != (video["width"], video["height"]):
                raise ValueError("Pose/native image dimensions differ")
            if frame_id in wanted:
                rgb = frame.to_ndarray(format="rgb24")
                metrics["decode_rgb_seconds"] += time.perf_counter() - tick
                seen.add(frame_id)
                yield frame_id, rgb
                tick = time.perf_counter()  # Exclude caller's pose and head work.
                if seen == wanted:
                    break
    metrics["decode_rgb_seconds"] += time.perf_counter() - tick
    if seen != wanted:
        raise ValueError("Native input ended before a requested pose frame")


class PoseModel:
    def __init__(self, weights, device="cuda:0"):
        import torch
        import torchvision
        from torchvision.models import resnet50
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        from torchvision.models.detection.keypoint_rcnn import KeypointRCNN
        from torchvision.models.detection._utils import overwrite_eps
        from torchvision.ops.misc import FrozenBatchNorm2d
        from ..event_expert_fusion_v001.solution import media_sha256

        if torchvision.__version__.split("+")[0] != "0.16.2":
            raise ValueError("Use the verified torchvision 0.16.2 environment")
        if media_sha256(weights) != POSE_SHA256:
            raise ValueError("Unexpected pose weights")
        self.torch, self.device = torch, torch.device(device)
        backbone = _resnet_fpn_extractor(resnet50(weights=None, norm_layer=FrozenBatchNorm2d), 3)
        self.model = KeypointRCNN(backbone, num_classes=2, num_keypoints=17, **CONSTRUCTOR_DEFAULTS)
        state = torch.load(Path(weights), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state, strict=True)
        overwrite_eps(self.model, 0.0)
        self.model.eval().to(self.device)

    def predict(self, rgb):
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected original RGB24")
        torch = self.torch
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)
        tensor = tensor.to(device=self.device, dtype=torch.float32).div_(255.)
        with torch.inference_mode():
            output = self.model([tensor])[0]
        # CPU transfer waits for the actual outputs; its cost stays in inference.
        raw = {key: value.detach().cpu().tolist() for key, value in output.items()}
        return [dict(person_index=i, box_xyxy=box, label=raw["labels"][i],
                     score=raw["scores"][i], keypoints=raw["keypoints"][i],
                     keypoint_scores=raw["keypoints_scores"][i])
                for i, box in enumerate(raw["boxes"])]
