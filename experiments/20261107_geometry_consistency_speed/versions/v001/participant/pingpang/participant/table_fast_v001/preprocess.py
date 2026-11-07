"""Same uint8 normalization values, looked up after the unchanged resize."""
import cv2
import numpy as np
import torch


# Each entry uses the parent's three float64 operations, then one float32 cast.
# There is no fused multiply/add or float32 approximation of normalization.
_VALUES = np.arange(256, dtype=np.float64)[:, None]
_LUT = ((_VALUES / 255. - [.485, .456, .406]) / [.229, .224, .225]).astype(np.float32)
_LUT = _LUT.reshape(256, 1, 3)
_LUT.flags.writeable = False


def prepare_table_tensor(rgb, resolution, scratch=None):
    resized = cv2.resize(rgb, resolution)
    if resized.dtype != np.uint8:
        # Retain the original dtype-dependent arithmetic outside native uint8.
        x = (resized / 255. - [.485, .456, .406]) / [.229, .224, .225]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1))).float()[None], scratch
    if scratch is None or scratch.shape != resized.shape or scratch.dtype != np.float32:
        scratch = np.empty(resized.shape, dtype=np.float32)
    cv2.LUT(resized, _LUT, dst=scratch)
    # The returned tensor owns fresh CHW memory; subsequent calls cannot mutate it.
    x = scratch.transpose(2, 0, 1).copy(order="C")
    return torch.from_numpy(x)[None], scratch
