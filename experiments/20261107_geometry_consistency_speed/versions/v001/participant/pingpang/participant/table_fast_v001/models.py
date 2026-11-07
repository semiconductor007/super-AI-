"""Public models with the fixed CPU table implementation substituted locally."""
import time

import numpy as np

from ..reference_native_evidence_v001.models import TABLE_VISIBILITY_PEAK
from ..streaming_3d_v001.models import PublicModels as StreamingModels
from .decode import extract_position_gaussian
from .preprocess import prepare_table_tensor


class PublicModels(StreamingModels):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.decode = extract_position_gaussian
        self._identity.update(table_cpu_implementation="table_fast_v001",
                              table_preprocess="uint8_exact_lookup_after_original_resize",
                              table_decode="same_scipy_minimize_small_cpu_windows")

    def infer_table(self, rgb):
        torch = self.torch
        start = time.perf_counter()
        x, self._scratch = prepare_table_tensor(rgb, self.resolution, self._scratch)
        x = x.to(self.device)
        torch.cuda.synchronize(self.device)
        self._seconds["table_prepare_and_transfer"] += time.perf_counter() - start
        with torch.inference_mode():
            heat = self._model_forward("table", self.table, x)
            if (heat.ndim != 4 or heat.shape[0] != 1 or heat.shape[1] != 13 or
                    not torch.isfinite(heat).all()):
                raise RuntimeError("Invalid/nonfinite public table heatmap")
            start = time.perf_counter()
            heat = heat.cpu()
            h, w = rgb.shape[:2]
            raw = self.decode(heat, w, h)[0]
            peak = heat.flatten(2).amax(2)[0].numpy()
            self._seconds["table_decode_cpu"] += time.perf_counter() - start
        if raw.shape != (13, 3) or not np.isfinite(raw).all() or not np.isfinite(peak).all():
            raise RuntimeError("Invalid/nonfinite public table coordinates")
        self._counts["table_model_completed"] += 1
        return {"keypoints_xy": raw[:, :2].tolist(),
                "visibility": (peak >= TABLE_VISIBILITY_PEAK).astype(int).tolist(),
                "raw_peak": peak.tolist()}
