"""Fixed operator comparison against 11/06 sources; no labels or GPU calls.

Only the three explicitly named public heatmaps from 10/15 are read. Their
hashes are checked before loading. Synthetic RGB tests inspect arithmetic and
ownership; neither synthetic nor saved-heat time is full-video inference FPS.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime, timezone, timedelta
import hashlib
import importlib
import json
from pathlib import Path
import statistics
import sys
import time
import traceback
from types import SimpleNamespace

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PARENT = ROOT / "experiments/20261106_streaming_3d_restore/versions/v001/participant/pingpang"
OVERLAY = EXP / "versions/v001/participant/pingpang/participant"
DEPS = Path("C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/z-keypoints-deps")
PUBLIC_HEATS = [
    ("v000001", 62, "a96e3ed706ff106bb5083eb165eb958cb38e5d407db74d60789d3eddc252fe50"),
    ("v000019", 89, "042c3e7046c3ec0a412fda051c7e342520300d77f190321b90880911d7728e44"),
    ("v000028", 50, "765456f480bd5dcaa7cf9085cc7d25bc7963e6c597739a20b9808a724af31410"),
]


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source_manifest():
    paths = list((OVERLAY / "table_fast_v001").glob("*.py")) + [Path(__file__)]
    parent_names = ["reference_native_evidence_v001/models.py",
                    "reference_native_evidence_v001/vendor/public_preprocess.py",
                    "reference_native_evidence_v001/vendor/table_source/tabledetection/helper_tabledetection.py",
                    "reference_native_evidence_v001/evidence.py", "streaming_3d_v001/models.py",
                    "streaming_3d_v001/solution.py", "streaming_3d_v001/perception.py",
                    "streaming_3d_v001/events.py", "streaming_3d_v001/fusion.py"]
    paths.extend(PARENT / "participant" / name for name in parent_names)
    return {str(p.relative_to(ROOT)).replace("\\", "/"): sha(p) for p in paths}


def prepare():
    path = EXP / "analysis/speed_protocol_v001.json"
    if path.exists():
        raise FileExistsError(path)
    write(path, dict(created_at=now(), candidate="table_fast_v001", parent="20261106_streaming_3d_restore/v001",
        fixed_changes=["uint8 normalization lookup table using same original float64 values then float32",
                       "same Gaussian minimize with NumPy argmax and 3x3 local zero padding"],
        held_fixed=["cv2.resize and RGB order", "all 13 keypoint fits", "objective/init/bounds/minimize defaults",
                    "original visibility and native coordinate scaling", "repair/strict geometry", "table/lifting weights",
                    "streaming references, workers and registration", "2D, 3D proposal and final event selection"],
        acceptance=["exact preprocessed float32 tensors including all 768 uint8/channel values",
                    "exact full coordinates and visibility on 3 fixed real heatmaps and synthetic borders/ties/fallback",
                    "exact parent _table_output including repair effective visibility",
                    "same attempted/completed counters, reset and close interface; inherited event lifecycle",
                    "local operator timing only; server same-heat/full-run validation still required"],
        sources=source_manifest(), public_heats=[dict(video_id=v, frame_id=f, sha256=h) for v, f, h in PUBLIC_HEATS],
        protected33_read=False, annotations_read=False, training=False,
        research=[dict(url="https://docs.opencv.org/4.11.0/d2/de8/group__core__array.html",
            conclusion="LUT supports uint8 source, per-channel 256-entry table and float32 destination; retain resize and arithmetic-generated values.",
            limit="Does not prove project speed or whole-model bitwise repeatability."),
            dict(url="https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.minimize.html",
            conclusion="jac=None uses 2-point finite differences; retain it because analytic jac changes solver path.",
            limit="Documentation is not installed-version equality evidence; run both decoders under the same existing SciPy."),
            dict(local_source="experiments/20261015_z_auto_trial/versions/v006/participant/pingpang/participant/z_auto_v001/reference_decode.py",
            conclusion="Old corner-first rejection avoided some fits but used old QC. Do not transplant into current repair reference contract.")]))
    print(str(path), flush=True)


def main(run_name):
    run = EXP / "runs" / run_name
    run.mkdir(parents=True, exist_ok=False)
    status = dict(status="running", started_at=now(), command=sys.argv, exit_code=None)
    write(run / "run_status.json", status)
    started = time.perf_counter()
    result = dict(scope="Local CPU fixed operators and model-wrapper contract; not GPU or complete FPS",
        real_heatmaps=3, table_forwards=0, lifting_forwards=0, training_runs=0,
        server_access=False, annotations_read=False, protected33_read=False)
    try:
        protocol = json.loads((EXP / "analysis/speed_protocol_v001.json").read_text(encoding="utf-8"))
        for path, expected in protocol["sources"].items():
            assert sha(ROOT / path) == expected, path
        result["protocol_sha256"] = sha(EXP / "analysis/speed_protocol_v001.json")
        result["sources"] = protocol["sources"]
        sys.path.insert(0, str(DEPS))
        sys.path.insert(0, str(PARENT))
        import numpy as np
        import torch
        import cv2
        import scipy
        import participant
        participant.__path__.insert(0, str(OVERLAY))
        from participant.table_fast_v001 import preprocess as fast_preprocess, decode as fast_decode
        from participant.reference_native_evidence_v001.vendor.public_preprocess import prepare_table_tensor as old_prepare
        from participant.reference_native_evidence_v001.evidence import _table_output
        from participant.reference_native_evidence_v001.models import PublicModels as OriginalModels
        from participant.streaming_3d_v001.models import PublicModels as StreamingModels
        from participant.table_fast_v001.models import PublicModels as FastModels
        from scipy.optimize import minimize
        torch.set_num_threads(2)
        cv2.setNumThreads(1)
        result["environment"] = dict(python=sys.version, torch=torch.__version__, numpy=np.__version__,
            scipy=scipy.__version__, opencv=cv2.__version__, torch_threads=2, cv_threads=1,
            reused_dependencies=str(DEPS), no_installs_or_upgrades=True)
        decoder_path = PARENT / "participant/reference_native_evidence_v001/vendor/table_source/tabledetection/helper_tabledetection.py"
        node = next(n for n in ast.parse(decoder_path.read_text(encoding="utf-8")).body
                    if isinstance(n, ast.FunctionDef) and n.name == "extract_position_torch_gaussian")
        scope = dict(np=np, torch=torch, F=torch.nn.functional, minimize=minimize,
                     THRESHOLD=.1, KEYPOINT_VISIBLE=1, KEYPOINT_INVISIBLE=0)
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(decoder_path), "exec"), scope)
        original_decode = scope[node.name]

        # Same arithmetic for every possible uint8 value in each input channel.
        rng = np.random.default_rng(20261107)
        byte_rgb = np.repeat(np.arange(256, dtype=np.uint8)[None, :, None], 3, axis=2)
        cases = [("all_768", byte_rgb, (256, 1)),
                 ("singleton", np.array([[[0, 128, 255]]], dtype=np.uint8), (1, 1)),
                 ("native_1080", rng.integers(0, 256, (1080, 1920, 3), dtype=np.uint8), (1600, 896)),
                 ("native_360", rng.integers(0, 256, (360, 640, 3), dtype=np.uint8), (1600, 896)),
                 ("odd_noncontiguous", rng.integers(0, 256, (301, 901, 3), dtype=np.uint8)[:, ::2], (399, 223)),
                 ("float32_fallback", rng.random((33, 51, 3), dtype=np.float32) * 255, (43, 29)),
                 ("float64_fallback", rng.random((33, 51, 3)) * 255, (43, 29))]
        result["preprocess"] = []
        for name, rgb, resolution in cases:
            old, _ = old_prepare(rgb, resolution)
            new, scratch = fast_preprocess.prepare_table_tensor(rgb, resolution)
            assert torch.equal(old, new), name
            frozen = new.clone()
            again, scratch = fast_preprocess.prepare_table_tensor(np.zeros_like(rgb), resolution, scratch)
            assert torch.equal(new, frozen), (name, "ownership")
            assert new.is_contiguous() and new.dtype == torch.float32
            result["preprocess"].append(dict(case=name, shape=list(rgb.shape), resolution=resolution,
                exact=True, retained_tensor_unchanged=True))
        print("Preprocess: all values, shapes and ownership exact", flush=True)

        # Fits on edge peaks, ties, flats, negative heat, batched and noncontiguous data.
        synthetic = []
        for name, heat in [("random_batch", torch.from_numpy(rng.random((2, 13, 9, 11), dtype=np.float32))),
                           ("flat_zero", torch.zeros((1, 13, 7, 9))),
                           ("flat_one", torch.ones((1, 13, 7, 9))),
                           ("negative", -torch.from_numpy(rng.random((1, 13, 7, 9), dtype=np.float32))),
                           ("singleton", torch.ones((1, 13, 1, 1)))]:
            synthetic.append((name, heat))
        for y, x in [(0, 0), (0, 8), (6, 0), (6, 8), (0, 4), (3, 0), (6, 4), (3, 8)]:
            heat = torch.zeros((1, 13, 7, 9)); heat[:, :, y, x] = .9
            synthetic.append((f"edge_{y}_{x}", heat))
        tied = torch.zeros((1, 13, 7, 9)); tied[:, :, 2:4, 3:5] = .9
        synthetic.append(("equal_peak_tie", tied))
        result["synthetic_decode"] = []
        for name, heat in synthetic:
            old = original_decode(heat, 853, 479)
            new = fast_decode.extract_position_gaussian(heat, 853, 479)
            assert np.array_equal(old, new), (name, float(np.max(np.abs(old - new))))
            result["synthetic_decode"].append(dict(case=name, exact=True, shape=list(heat.shape)))
        # Forced failure proves fallback averaging, including zero padding ties.
        failure = lambda *args, **kwargs: SimpleNamespace(success=False)
        scope["minimize"], fast_decode.minimize = failure, failure
        try:
            for name, heat in synthetic:
                assert np.array_equal(original_decode(heat, 853, 479),
                    fast_decode.extract_position_gaussian(heat, 853, 479)), (name, "fallback")
        finally:
            scope["minimize"] = fast_decode.minimize = minimize
        result["optimizer_failure_cases_exact"] = len(synthetic)
        print("Synthetic Gaussian and forced-failure outputs exact", flush=True)

        real = []
        result["real_decode"] = []
        for video, frame, expected in PUBLIC_HEATS:
            path = ROOT / f"experiments/20261015_z_auto_trial/runs/remaining_cost_audit_v001/{video}_heat.npy"
            assert sha(path) == expected
            heat = torch.from_numpy(np.load(path, allow_pickle=False))
            assert tuple(heat.shape) == (1, 13, 224, 400) and torch.isfinite(heat).all()
            real.append((video, heat))
            comparisons = []
            for width, height in [(1920, 1080), (640, 360), (853, 479)]:
                old = original_decode(heat, width, height)
                new = fast_decode.extract_position_gaussian(heat, width, height)
                assert np.array_equal(old, new), (video, float(np.max(np.abs(old-new))))
                peak = heat.flatten(2).amax(2)[0].numpy()
                def row(raw):
                    return dict(keypoints_xy=raw[0, :, :2].tolist(), visibility=(peak >= .1).astype(int).tolist(), raw_peak=peak.tolist())
                a, b = _table_output(row(old), width, height, "repair"), _table_output(row(new), width, height, "repair")
                assert a == b
                comparisons.append(dict(width=width, height=height, exact_coordinates=True,
                    exact_geometry_and_effective_visibility=True, branch=a["branch"], geometry_reason=a["geometry"]["reason"]))
            result["real_decode"].append(dict(video_id=video, frame_id=frame, heat_sha256=expected,
                comparisons=comparisons))
        print("Three real heatmaps: coordinates and repair results exact at three native sizes", flush=True)

        # PublicModels wrapper with a captured real heatmap and a CPU-only device
        # facade. It exercises counters/failure/reset/close, without model forwards.
        facade = SimpleNamespace(inference_mode=torch.inference_mode, isfinite=torch.isfinite,
                                 cuda=SimpleNamespace(synchronize=lambda device: None))
        def wrapper(cls, heat):
            obj = cls.__new__(cls)
            obj.torch, obj.device, obj.resolution = facade, "cpu", (1600, 896)
            obj._scratch = None
            obj._counts = dict(table_model_attempts=0, table_model_completed=0,
                lifting_model_attempts=0, lifting_model_completed=0,
                lifting_windows_attempted=0, lifting_windows_completed=0)
            obj._seconds = dict(table_forward_cuda_sync=0., table_decode_cpu=0.,
                table_prepare_and_transfer=0., lifting_forward_cuda_sync=0., lifting_pack_and_transfer=0.)
            obj.decode = fast_decode.extract_position_gaussian if cls is FastModels else original_decode
            def captured(value):
                obj.input_capture = value.clone()
                return heat
            obj.table = captured
            return obj
        old, new = wrapper(StreamingModels, real[0][1]), wrapper(FastModels, real[0][1])
        rgb = cases[2][1]
        assert old.infer_table(rgb) == new.infer_table(rgb)
        assert torch.equal(old.input_capture, new.input_capture)
        assert old._counts == new._counts
        assert FastModels.reset_video_counters is StreamingModels.reset_video_counters
        old.reset_video_counters(); new.reset_video_counters()
        assert old._counts == new._counts and not any(new._counts.values())
        assert old._seconds == new._seconds and not any(new._seconds.values())
        bad = real[0][1].clone(); bad[0, 0, 0, 0] = float("nan")
        for cls in (StreamingModels, FastModels):
            obj = wrapper(cls, bad)
            try:
                obj.infer_table(rgb)
            except RuntimeError as error:
                assert "nonfinite" in str(error)
            else:
                raise AssertionError("Nonfinite heat was accepted")
            assert obj._counts["table_model_attempts"] == 1 and obj._counts["table_model_completed"] == 0
            obj.close()
            assert obj._scratch is obj.table is obj.lifting is None
        from participant.streaming_3d_v001.solution import Solution as ParentSolution
        from participant.table_fast_v001.solution import Solution as FastSolution
        inherited = ["reset", "_start_spatial", "process_frame", "finish_video", "_write_error", "_write_json"]
        assert all(getattr(FastSolution, name) is getattr(ParentSolution, name) for name in inherited)
        result["wrapper_contract"] = dict(exact_input_and_output=True, exact_attempt_completed_counts=True,
            inherited_reset=True, exact_reset_counters=True, nonfinite_rejection_and_cleanup=True,
            inherited_solution_methods=inherited, real_model_forward_calls=0,
            note="CPU facade for CUDA synchronization only; not GPU integration acceptance")
        print("Wrapper counters, lifecycle, errors and inherited Solution methods verified", flush=True)

        # Warmed alternating operator timing, fixed repeats. No best-of selection.
        bench = dict(preprocess={}, decode={})
        old_scratch = new_scratch = None
        for arm in ("old", "new"):
            values = []
            for _ in range(2):
                if arm == "old": _, old_scratch = old_prepare(rgb, (1600, 896), old_scratch)
                else: _, new_scratch = fast_preprocess.prepare_table_tensor(rgb, (1600, 896), new_scratch)
            bench["preprocess"][arm] = values
            bench["decode"][arm] = []
        for repeat in range(12):
            for arm in (("old", "new") if repeat % 2 == 0 else ("new", "old")):
                tick = time.perf_counter()
                if arm == "old": _, old_scratch = old_prepare(rgb, (1600, 896), old_scratch)
                else: _, new_scratch = fast_preprocess.prepare_table_tensor(rgb, (1600, 896), new_scratch)
                bench["preprocess"][arm].append(time.perf_counter() - tick)
        for repeat in range(8):
            for arm in (("old", "new") if repeat % 2 == 0 else ("new", "old")):
                tick = time.perf_counter()
                for _, heat in real:
                    if arm == "old": original_decode(heat, 1920, 1080)
                    else: fast_decode.extract_position_gaussian(heat, 1920, 1080)
                bench["decode"][arm].append(time.perf_counter() - tick)
        for stage in bench.values():
            stage["old_median_seconds"] = statistics.median(stage["old"])
            stage["new_median_seconds"] = statistics.median(stage["new"])
            stage["median_reduction_percent"] = 100 * (1 - stage["new_median_seconds"] / stage["old_median_seconds"])
        result["timing"] = dict(measurements=bench,
            scope="Same-process warmed alternating local CPU operators; prep one synthetic 1920x1080 RGB and decode three real 1x13x224x400 heatmaps per repeat. No transfer/model/streaming/full FPS.")
        result["status"] = "ok"
        result["elapsed_seconds"] = time.perf_counter() - started
        write(run / "result.json", result)
        write(EXP / "analysis/speed_local_validation_v001.json", result)
        status.update(status="ok", finished_at=now(), exit_code=0, wall_seconds=result["elapsed_seconds"])
        write(run / "run_status.json", status)
        print(json.dumps(dict(status="ok", timing=bench, wall_seconds=result["elapsed_seconds"]), indent=2), flush=True)
    except BaseException as error:
        status.update(status="failed", finished_at=now(), exit_code=1, error=repr(error),
                      wall_seconds=time.perf_counter() - started)
        write(run / "run_status.json", status)
        write(run / "partial_result.json", result)
        (run / "exception.txt").write_text(traceback.format_exc(), encoding="utf-8")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run-name")
    args = parser.parse_args()
    if args.prepare:
        prepare()
    elif args.run_name:
        main(args.run_name)
    else:
        parser.error("Choose --prepare or --run-name")
