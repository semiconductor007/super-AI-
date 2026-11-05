"""Only the frozen public table model; no lifting, registration or downloads."""
import ast
import time

import numpy as np

from ..reference_native_evidence_v001 import models as public

BATCH_SIZE = 4


def gaussian_decoder():
    """Load the unchanged public CPU decoder without its dataset imports."""
    import torch
    from scipy.optimize import minimize
    path = public._require_hash(public.ROOT / "vendor/table_source/tabledetection/helper_tabledetection.py",
                                public.TABLE_DECODE_SHA256)
    node = next(node for node in ast.parse(path.read_text(encoding="utf-8")).body
                if isinstance(node, ast.FunctionDef) and node.name == "extract_position_torch_gaussian")
    scope = dict(np=np, torch=torch, F=torch.nn.functional, minimize=minimize,
                 THRESHOLD=public.TABLE_VISIBILITY_PEAK, KEYPOINT_VISIBLE=1, KEYPOINT_INVISIBLE=0)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), scope)
    return scope[node.name]


class TableModel:
    def __init__(self, table_weights, device="cuda:0"):
        begin = time.perf_counter()
        table_weights = public._require_hash(table_weights, public.TABLE_SHA256)
        public._install_dependencies()
        import cv2
        import torch
        from segformer_plusplus.build_model import create_model

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The table-only runtime requires its explicit CUDA device")
        cv2.setNumThreads(1)
        torch.set_num_threads(2)
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
        checkpoint = torch.load(table_weights, map_location="cpu", weights_only=True)
        resolution = checkpoint["additional_info"]["image_resolution"]
        if len(resolution) != 2 or any(isinstance(v, bool) or int(v) != v or v <= 0 for v in resolution):
            raise ValueError("Invalid original table model resolution")
        self.resolution = tuple(int(v) for v in resolution)
        self.batch_size = BATCH_SIZE

        class TableTopology(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = create_model(backbone="b2", tome_strategy="bsm_hq",
                                          out_channels=13, pretrained=False)

            def forward(self, inputs):
                return self.model(inputs)

        self.table = TableTopology()
        self.table.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.table.to(self.device).eval()
        self.decode = gaussian_decoder()
        self._scratch = None
        self.reset_video_counters()
        torch.cuda.synchronize(self.device)
        self.identity = dict(table_sha256=public.TABLE_SHA256, table_decode_sha256=public.TABLE_DECODE_SHA256,
                             dependency_sha256=public.DEPENDENCIES_SHA256, table_resolution=list(self.resolution),
                             batch_size=BATCH_SIZE, device=str(self.device), strict_load=True,
                             pretrained_backbone_download=False, lifting_model_loaded=False,
                             model_load_seconds=time.perf_counter()-begin, warmup_calls=0,
                             timing_scope="forward_cuda_sync synchronizes CUDA; decode_cpu includes heatmap device-to-host transfer and original CPU Gaussian fitting")

    def reset_video_counters(self):
        self.counts = dict(model_attempts=0, model_completed=0, frames_attempted=0, frames_completed=0)
        self.seconds = dict(prepare_and_transfer=0., forward_cuda_sync=0., decode_cpu=0.)

    def infer_batch(self, images, width, height):
        """Images are cached original-resolution-policy uint8 RGB; sizes are native."""
        from ..reference_native_evidence_v001.vendor.public_preprocess import prepare_table_tensor
        torch = self.torch
        if not 1 <= len(images) <= BATCH_SIZE:
            raise ValueError("A table batch must contain one to four images")
        tensors = []
        started = time.perf_counter()
        for rgb in images:
            if rgb.dtype != np.uint8 or rgb.shape != (self.resolution[1], self.resolution[0], 3):
                raise ValueError("Unexpected cached table RGB shape or dtype")
            tensor, self._scratch = prepare_table_tensor(rgb, self.resolution, self._scratch)
            tensors.append(tensor)
        inputs = torch.cat(tensors, dim=0).to(self.device)
        torch.cuda.synchronize(self.device)
        self.seconds["prepare_and_transfer"] += time.perf_counter()-started
        self.counts["model_attempts"] += 1
        self.counts["frames_attempted"] += len(images)
        with torch.inference_mode():
            started = time.perf_counter()
            try:
                heat = self.table(inputs)
                torch.cuda.synchronize(self.device)
            finally:
                self.seconds["forward_cuda_sync"] += time.perf_counter()-started
            if heat.ndim != 4 or tuple(heat.shape[:2]) != (len(images), 13) or not torch.isfinite(heat).all():
                raise RuntimeError("Invalid or nonfinite batched table heatmap")
            self.counts["model_completed"] += 1
            started = time.perf_counter()
            try:
                heat = heat.cpu()
                raw = self.decode(heat, width, height)
                peak = heat.flatten(2).amax(2).numpy()
                if raw.shape != (len(images), 13, 3) or not np.isfinite(raw).all() or not np.isfinite(peak).all():
                    raise RuntimeError("Invalid or nonfinite batched table keypoints")
                results = [dict(keypoints_xy=raw[i, :, :2].tolist(),
                                visibility=(peak[i] >= public.TABLE_VISIBILITY_PEAK).astype(int).tolist(),
                                raw_peak=peak[i].tolist()) for i in range(len(images))]
            finally:
                self.seconds["decode_cpu"] += time.perf_counter()-started
        self.counts["frames_completed"] += len(images)
        return results

    def receipt(self):
        return dict(**self.identity, counts=dict(self.counts), timing_seconds=dict(self.seconds))
