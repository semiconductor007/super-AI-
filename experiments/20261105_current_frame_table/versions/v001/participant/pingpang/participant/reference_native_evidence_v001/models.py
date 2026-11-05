"""Strict public-weight loaders, independent of every historical Solution.

Importing this module does not import torch, deserialize a model, or download
anything. PublicModels is constructed once by the authorized batch runner.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import numpy as np

ROOT = Path(__file__).resolve().parent
TABLE_SHA256 = "160e1a9b2d0236b501dc4a4d38bbfb39315eeef6de5d8c11770452623ff102df"
LIFTING_SHA256 = "fde58a8d07da9945220253ffc33acf26de3e83cb185ebe0dce44ea7835db1c77"
DEPENDENCIES_SHA256 = "bc8c44f5159c9d4077bb7730a35f68470735a3320516227c7a219847b49506d2"
UPSTREAM_MODEL_SHA256 = "da83fb2462924168bed4fb6bf98c26507cae8638d7cccac0c5fccb1cb53e3eba"
TABLE_DECODE_SHA256 = "b9339dced3545d585db314d0e2aa71dfc827059d79b7f4644a9752b200d95182"
OBSERVATION_CONFIDENCE = .75
TABLE_VISIBILITY_PEAK = .1
TORCH_THREADS = 2


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _require_hash(path, expected):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or digest(path) != expected:
        raise ValueError(f"Asset SHA mismatch: {path.name}")
    return path


def verify_copied_sources():
    rows = json.loads((ROOT / "source_assets.json").read_text(encoding="utf-8"))["files"]
    paths = [r["path"] for r in rows]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate copied-source identity")
    for row in rows:
        path = (ROOT / row["path"]).resolve()
        if not path.is_relative_to(ROOT) or not path.is_file():
            raise ValueError("Copied source outside package")
        _require_hash(path, row["sha256"])
        if path.stat().st_size != row["bytes"]:
            raise ValueError("Copied-source size mismatch")
    return {"manifest_sha256": digest(ROOT / "source_assets.json"), "files_verified": len(rows)}


def pack_windows(windows, table_xy, visibility, width, height):
    """Same public-model arithmetic, with native-second times and explicit pad.

Each window is {xy: Nx2 registered native pixels, times: N actual PTS seconds}.
There is no interpolation or implicit fixed-rate sampling.
"""
    if not windows:
        raise ValueError("Empty lifting batch")
    if (not np.isfinite([width, height]).all() or min(width, height) <= 0 or
            int(width) != width or int(height) != height):
        raise ValueError("Invalid native dimensions")
    table = np.asarray(table_xy, dtype=float)
    visible = np.asarray(visibility)
    if (table.shape != (13, 2) or visible.shape != (13,) or
            not np.isfinite(table).all() or not np.isin(visible, [0, 1]).all()):
        raise ValueError("Invalid table tokens")
    size = max(50, max(len(w["xy"]) + 1 for w in windows))
    batch = len(windows)
    ball = np.zeros((batch, size, 2), np.float32)
    times = np.zeros((batch, size), np.float32)
    mask = np.zeros((batch, size), np.float32)
    tb = np.ones((batch, 13, 3), np.float32)
    for j, window in enumerate(windows):
        xy = np.asarray(window["xy"], dtype=float)
        t = np.asarray(window["times"], dtype=float)
        if (xy.ndim != 2 or xy.shape[1:] != (2,) or len(xy) < 5 or
                t.shape != (len(xy),) or not np.isfinite(xy).all() or
                not np.isfinite(t).all() or not np.all(np.diff(t) > 0)):
            raise ValueError("Invalid lifting window")
        n = len(xy)
        ball[j, :n] = xy / [width, height]
        times[j, :n] = t - t[0]
        mask[j, :n] = 1
        tb[j, :, :2] = table / [width, height]
        tb[j, :, 2] = visible
    for tensor in (ball, tb, mask, times):
        if not np.isfinite(tensor).all():
            raise ValueError("Nonfinite packed model input")
    return ball, tb, mask, times


def _install_dependencies():
    archive = _require_hash(ROOT / "runtime_dependencies.zip", DEPENDENCIES_SHA256)
    # This is a pinned participant-local source archive, not a package install.
    for path in (archive, ROOT / "vendor"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)


def _lifting_module(np_module):
    source = ROOT / "vendor/uplifting_source"
    path = _require_hash(source / "uplifting/model.py", UPSTREAM_MODEL_SHA256)
    wanted = {"HEIGHT", "WIDTH", "MAX_FPS", "TABLE_HEIGHT", "TABLE_LENGTH", "TABLE_WIDTH",
              "table_points", "KEYPOINT_VISIBLE", "KEYPOINT_INVISIBLE"}
    scope = {"np": np_module}
    for source_path in (source / "tabledetection/helper_tabledetection.py",
                        source / "uplifting/helper.py"):
        for node in ast.parse(source_path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Assign):
                names = {n.id for target in node.targets for n in ast.walk(target)
                         if isinstance(n, ast.Name)}
                if names and names <= wanted:
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(source_path), "exec"), scope)
    helper = types.ModuleType("uplifting.helper")
    for name in wanted:
        setattr(helper, name, scope[name])
    parent = types.ModuleType("uplifting")
    parent.__path__ = []
    saved = {name: sys.modules.get(name) for name in ("uplifting", "uplifting.helper")}
    try:
        sys.modules["uplifting"] = parent
        sys.modules["uplifting.helper"] = helper
        spec = importlib.util.spec_from_file_location("native_dual_frozen_uplifting", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return module


class PublicModels:
    """One eager strict load, no warmup calls, explicit CUDA device only."""

    def __init__(self, *, table_weights, lifting_weights, device="cuda:0", batch_size=16):
        begin = time.perf_counter()
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or not 1 <= batch_size <= 64:
            raise ValueError("batch_size must be an integer in [1,64]")
        sources = verify_copied_sources()
        table_weights = _require_hash(table_weights, TABLE_SHA256)
        lifting_weights = _require_hash(lifting_weights, LIFTING_SHA256)
        _install_dependencies()
        import cv2
        import torch
        from scipy.optimize import minimize
        from segformer_plusplus.build_model import create_model
        from .vendor.backend_compat import install

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("Public evidence batch requires its explicit available CUDA device")
        cv2.setNumThreads(1)
        torch.set_num_threads(TORCH_THREADS)
        self.batch_size = batch_size
        self._counts = {"table_model_attempts": 0, "table_model_completed": 0,
                        "lifting_model_attempts": 0, "lifting_model_completed": 0,
                        "lifting_windows_attempted": 0, "lifting_windows_completed": 0}
        self._seconds = {"table_forward_cuda_sync": 0., "table_decode_cpu": 0.,
                         "table_prepare_and_transfer": 0., "lifting_forward_cuda_sync": 0.,
                         "lifting_pack_and_transfer": 0.}
        self._scratch = None
        ck = torch.load(table_weights, map_location="cpu", weights_only=True)
        self.resolution = ck["additional_info"]["image_resolution"]
        if (len(self.resolution) != 2 or any(isinstance(v, bool) or int(v) != v or v <= 0
                                            for v in self.resolution)):
            raise ValueError("Invalid public table image resolution metadata")
        self.resolution = tuple(int(v) for v in self.resolution)

        class TableTopology(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.model = create_model(backbone="b2", tome_strategy="bsm_hq",
                                          out_channels=13, pretrained=False)

            def forward(self, x):
                return self.model(x)

        self.table = TableTopology()
        self.table.load_state_dict(ck["model_state_dict"], strict=True)
        self.table.to(self.device).eval()
        decoder_path = _require_hash(ROOT / "vendor/table_source/tabledetection/helper_tabledetection.py",
                                     TABLE_DECODE_SHA256)
        node = next(n for n in ast.parse(decoder_path.read_text(encoding="utf-8")).body
                    if isinstance(n, ast.FunctionDef) and n.name == "extract_position_torch_gaussian")
        scope = dict(np=np, torch=torch, F=torch.nn.functional, minimize=minimize,
                     THRESHOLD=.1, KEYPOINT_VISIBLE=1, KEYPOINT_INVISIBLE=0)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(decoder_path), "exec"), scope)
        self.decode = scope[node.name]
        module = _lifting_module(np)
        ck = torch.load(lifting_weights, map_location="cpu", weights_only=True)
        info = ck["additional_info"]
        expected = dict(name="connectstage", size="large", tabletoken_mode="dynamic", time_rotation="new")
        if any(info.get(k) != v for k, v in expected.items()):
            raise ValueError("Unexpected public lifting architecture metadata")
        self.lifting = module.get_model(name=info["name"], size=info["size"],
                                        mode=info["tabletoken_mode"], time_rotation=info["time_rotation"])
        self.lifting.load_state_dict(ck["model_state_dict"], strict=True)
        install(module, torch)  # module-local all-masked-query repair, no global torch patch
        self.lifting.to(self.device).eval()
        torch.cuda.synchronize(self.device)
        self._identity = dict(table_sha256=TABLE_SHA256, lifting_sha256=LIFTING_SHA256,
                              dependency_sha256=DEPENDENCIES_SHA256, copied_sources=sources,
                              device=str(self.device), torch=torch.__version__, numpy=np.__version__,
                              opencv=cv2.__version__, batch_size=batch_size, torch_threads=TORCH_THREADS,
                              cv_threads=1, table_resolution=list(self.resolution), lifting_config=expected,
                              model_load_seconds=time.perf_counter()-begin,
                              pretrained_backbone_download=False, strict_load=True,
                              position_only_optimization=False, warmup_calls=0)

    def _model_forward(self, kind, function, *args, window_count=0):
        """An exception still counts an attempted call and all submitted windows."""
        self._counts[kind + "_model_attempts"] += 1
        if kind == "lifting":
            self._counts["lifting_windows_attempted"] += window_count
        start = time.perf_counter()
        try:
            value = function(*args)
            self.torch.cuda.synchronize(self.device)
            return value
        finally:
            self._seconds[kind + "_forward_cuda_sync"] += time.perf_counter()-start

    def infer_table(self, rgb):
        from .vendor.public_preprocess import prepare_table_tensor
        torch = self.torch
        start = time.perf_counter()
        x, self._scratch = prepare_table_tensor(rgb, self.resolution, self._scratch)
        x = x.to(self.device)
        torch.cuda.synchronize(self.device)
        self._seconds["table_prepare_and_transfer"] += time.perf_counter()-start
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
            self._seconds["table_decode_cpu"] += time.perf_counter()-start
        if raw.shape != (13, 3) or not np.isfinite(raw).all() or not np.isfinite(peak).all():
            raise RuntimeError("Invalid/nonfinite public table coordinates")
        self._counts["table_model_completed"] += 1
        # Upstream Gaussian helper overwrites its third column; derive visibility
        # from the original heatmap peaks as the historical wrapper did.
        return {"keypoints_xy": raw[:, :2].tolist(),
                "visibility": (peak >= TABLE_VISIBILITY_PEAK).astype(int).tolist(),
                "raw_peak": peak.tolist()}

    def predict_positions(self, windows, table_xy, visibility, width, height):
        torch = self.torch
        outputs = []
        for offset in range(0, len(windows), self.batch_size):
            batch = windows[offset:offset+self.batch_size]
            start = time.perf_counter()
            packed = pack_windows(batch, table_xy, visibility, width, height)
            tensors = [torch.from_numpy(value).to(self.device) for value in packed]
            torch.cuda.synchronize(self.device)
            self._seconds["lifting_pack_and_transfer"] += time.perf_counter()-start
            with torch.inference_mode():
                rotation, position = self._model_forward("lifting", self.lifting, *tensors,
                                                         window_count=len(batch))
                if (tuple(position.shape) != (len(batch), packed[0].shape[1], 3) or
                        not torch.isfinite(position).all() or not torch.isfinite(rotation).all()):
                    raise RuntimeError("Invalid/nonfinite public lifting output")
                values = position.cpu().numpy()
            self._counts["lifting_model_completed"] += 1
            self._counts["lifting_windows_completed"] += len(batch)
            for j, window in enumerate(batch):
                outputs.append(values[j, :len(window["xy"])].copy())
        return outputs

    def receipt(self):
        return {**self._identity, "counts": dict(self._counts), "timing_seconds": dict(self._seconds),
                "timing_scope": "CUDA forward clocks synchronize explicit device; pack/transfer and table CPU decode separate; load excluded from per-video extract wall."}

    def close(self):
        """Release owned tensors; does not change the global CUDA device."""
        self._scratch = None
        self.table = None
        self.lifting = None
