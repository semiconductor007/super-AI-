"""ImageNet MobileNetV3-small frozen features from a complete observed ROI."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

WEIGHTS_URL = "https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth"
WEIGHTS_SHA256 = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
FEATURE_DIMENSION = 576
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def preprocess_rois(images):
    """PIL BILINEAR directly resizes the whole RGB ROI to 224; no center crop.

    This intentionally differs from the official resize256/center-crop224
    classification transform, preserving the full local ball/context ROI.
    """
    if not images:
        return torch.empty((0, 3, 224, 224), dtype=torch.float32)
    arrays = []
    for rgb in images:
        if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or not rgb.size:
            raise ValueError("Expected a nonempty uint8 RGB ROI")
        resized = Image.fromarray(rgb).resize((224, 224), resample=Image.Resampling.BILINEAR)
        arrays.append(np.asarray(resized).copy())
    tensor = torch.from_numpy(np.stack(arrays)).permute(0, 3, 1, 2).float().div_(255.0)
    return (tensor - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[None, :, None, None]


class FrozenVisualEncoder(nn.Module):
    def __init__(self, weights, device="cpu"):
        super().__init__()
        path = Path(weights)
        if hashlib.sha256(path.read_bytes()).hexdigest() != WEIGHTS_SHA256:
            raise ValueError("The fixed official ImageNet weights SHA256 differs")
        complete = mobilenet_v3_small(weights=None)
        complete.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
        self.features = complete.features
        self.requires_grad_(False)
        self.to(device)
        self.train(False)

    def train(self, mode=True):
        # No caller may accidentally update pretrained BatchNorm statistics.
        return super().train(False)

    @torch.inference_mode()
    def forward(self, tensor):
        if tensor.ndim != 4 or tuple(tensor.shape[1:]) != (3, 224, 224):
            raise ValueError("Expected normalized N x 3 x 224 x 224 input")
        values = self.features(tensor)
        result = torch.nn.functional.adaptive_avg_pool2d(values, 1).flatten(1)
        if result.shape != (len(tensor), FEATURE_DIMENSION) or not torch.isfinite(result).all():
            raise ValueError("Unexpected frozen visual feature shape or values")
        return result

    def encode_rois(self, images):
        device = next(self.parameters()).device
        return self(preprocess_rois(images).to(device)).cpu().numpy().astype(np.float32, copy=False)
