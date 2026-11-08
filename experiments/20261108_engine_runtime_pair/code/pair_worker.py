"""One guarded official run, or 16 fixed-input forwards; no build or scoring."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import time

WINDOWS = {"v000001": 1, "v000019": 53, "v000047": 27, "v000085": 184}
ENGINE_SHA = {"old": "ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a",
              "new": "dfd9c512c85d8f7ef43fff5040187a01e098ee27c330f887b83d8768a6f4786e"}
ENV_KEYS = {"CUDA_VISIBLE_DEVICES", "NVIDIA_TF32_OVERRIDE", "OMP_NUM_THREADS",
            "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "OMP_DYNAMIC", "MKL_DYNAMIC", "OMP_PROC_BIND", "OMP_PLACES",
            "CUBLAS_WORKSPACE_CONFIG", "OMP_WAIT_POLICY", "KMP_AFFINITY", "KMP_BLOCKTIME",
            "LD_LIBRARY_PATH", "PATH", "PYTHONPATH", "SOLUTION", "DECODER"}


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def command(argv):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, errors="replace", timeout=20)
        return {"argv": argv, "returncode": p.returncode, "stdout": p.stdout, "stderr": p.stderr}
    except Exception as exc:
        return {"argv": argv, "unavailable": str(exc)}


def file_id(path, hashed=False):
    p = Path(path).resolve()
    row = {"path": str(p), "bytes": p.stat().st_size}
    if hashed:
        row["sha256"] = sha(p)
    return row


def loaded_libraries():
    result = []
    maps = Path("/proc/self/maps")
    if not maps.exists():
        return [{"unavailable": "/proc/self/maps"}]
    paths = {line.split()[-1] for line in maps.read_text().splitlines() if "/" in line}
    for name in sorted(paths):
        if re.search(r"lib(avcodec|avformat|avutil|swscale|cuda|cudnn|cublas|nvinfer|nvonnxparser|torch|gomp|mkl|openblas)", Path(name).name):
            try:
                result.append(file_id(name, bool(re.search(r"lib(avcodec|avformat|avutil|swscale)", Path(name).name))))
            except OSError as exc:
                result.append({"path": name, "unavailable": str(exc)})
    return result


def state():
    import torch
    import cv2
    return {"torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "opencv_threads": cv2.getNumThreads(), "opencv_optimized": cv2.useOptimized(),
            "torch_flags": {"cudnn_benchmark": torch.backends.cudnn.benchmark, "cudnn_deterministic": torch.backends.cudnn.deterministic,
                            "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32, "matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()},
            "gpu": command(["nvidia-smi", "--query-gpu=index,name,uuid,pci.bus_id,driver_version,temperature.gpu,clocks.sm,clocks.mem,utilization.gpu,memory.used", "--format=csv,noheader"]),
            "gpu_processes": command(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader"]),
            "loaded_libraries": loaded_libraries()}


def identity():
    started = time.monotonic()
    result = {"collection_outside_official_timing": True, "pid": os.getpid(), "python": {"version": sys.version, **file_id(sys.executable)},
              "environment": {key: os.environ.get(key) for key in sorted(ENV_KEYS | {k for k in os.environ if k.startswith("PINGPANG_")})},
              "cpu": command(["lscpu"]), "affinity": sorted(os.sched_getaffinity(0)), "modules": {}}
    for name in ("torch", "numpy", "tensorrt", "av", "cv2"):
        try:
            module = importlib.import_module(name)
            result["modules"][name] = {"version": getattr(module, "__version__", None), "path": module.__file__}
            if name == "av":
                result["pyav_library_versions"] = module.library_versions
            if name == "torch":
                result["torch_cuda"] = module.version.cuda
                result["cudnn"] = module.backends.cudnn.version()
        except Exception as exc:
            result["modules"][name] = {"unavailable": str(exc)}
    distributions = {}
    for name in ("onnxruntime-gpu", "onnxruntime"):
        try:
            distributions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            distributions[name] = None
    spec = importlib.util.find_spec("onnxruntime")
    result["modules"]["onnxruntime"] = {"distributions": distributions, "path": spec.origin if spec else None, "imported_for_identity": False}
    binary = shutil.which("ffmpeg")
    result["ffmpeg"] = {"unavailable": "not found"} if not binary else file_id(binary, True)
    if binary:
        result["ffmpeg"].update({"version": command([binary, "-version"]), "buildconf": command([binary, "-buildconf"]), "ldd": command(["ldd", binary])})
        libraries = re.findall(r"(?:=>\s+)?(/\S+)", result["ffmpeg"]["ldd"].get("stdout", ""))
        result["ffmpeg"]["key_libraries"] = [file_id(p, True) for p in sorted(set(libraries)) if re.search(r"lib(avcodec|avformat|avutil|swscale)", Path(p).name)]
    result["before_run"] = state()
    result["pre_collection_seconds"] = time.monotonic() - started
    return result


def run_official(args):
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    target = output / "runtime_identity.json"
    if target.exists() or (output / "run_status.json").exists():
        raise RuntimeError("Refusing to overwrite an existing run")
    task = args.run_task.resolve()
    sys.path.insert(0, str(task))
    os.chdir(task)
    import core.trt as trt_core
    def no_build(*unused_args, **unused_kwargs):
        raise RuntimeError("Fixed-engine comparison forbids TensorRT engine building")
    trt_core.build_engine = no_build
    report = identity()
    sys.argv = [str(task / "run.py"), "--input", str(args.input.resolve()), "--output", str(output),
                "--solution", "participant.engine_input_probe_v001:Solution", "--decoder", "gpu", "--timeout-sec", "300"]
    report.update({"official_argv": sys.argv, "build_guard": "in-memory core.trt.build_engine raises", "started_unix": time.time()})
    write_json(target, report)
    try:
        runpy.run_path(str(task / "run.py"), run_name="__main__")
    except SystemExit as exc:
        report["official_exit_code"] = exc.code
        raise
    except BaseException as exc:
        report["official_exception"] = repr(exc)
        raise
    finally:
        started = time.monotonic()
        report["official_finished_unix"] = time.time()
        report["after_run"] = state()
        report["post_collection_seconds"] = time.monotonic() - started
        write_json(target, report)


def replay(args):
    import numpy as np
    import torch
    import tensorrt as trt
    sys.path.insert(0, str(args.replay_task.resolve()))
    from core.trt import TrtModel
    args.output.mkdir(parents=True, exist_ok=False)
    target = args.output / "result.json"
    report = {"scope": "four OLD captured tensors; two engines; two repetitions; no scoring", "forward_count": 0, "engines": {}, "windows": []}
    write_json(target, {**report, "status": "initializing"})
    try:
        for name in ENGINE_SHA:
            if sha(getattr(args, name + "_engine")) != ENGINE_SHA[name]:
                raise RuntimeError("Frozen " + name + " engine SHA mismatch")
        torch.cuda.set_device(0)
        models = {name: TrtModel(path) for name, path in (("old", args.old_engine), ("new", args.new_engine))}
        for name, model in models.items():
            engine = model.engine
            bindings = [{"name": engine.get_binding_name(i), "input": engine.binding_is_input(i),
                         "shape": list(engine.get_binding_shape(i)), "dtype": str(engine.get_binding_dtype(i))} for i in range(engine.num_bindings)]
            if engine.num_bindings != 2 or sum(b["input"] for b in bindings) != 1 or any(engine.get_binding_dtype(i) != trt.float32 for i in range(engine.num_bindings)):
                raise RuntimeError("Expected one float32 input and one float32 output binding")
            if model.input_shape != (1, 9, 288, 512) or model.output_shape != (1, 3, 288, 512):
                raise RuntimeError("Unexpected fixed ball engine shape")
            report["engines"][name] = {**file_id(getattr(args, name + "_engine"), True), "bindings": bindings}
    except BaseException as exc:
        write_json(target, {**report, "status": "failed", "error": repr(exc)})
        raise
    def digest(x):
        return hashlib.sha256(x.tobytes(order="C")).hexdigest()
    def difference(a, b):
        delta = np.abs(a.astype(np.float64) - b.astype(np.float64))
        return {"byte_equal": digest(a) == digest(b), "different_values": int(np.count_nonzero(a != b)), "max_abs": float(delta.max()), "mean_abs": float(delta.mean())}
    try:
        for video, center in WINDOWS.items():
            ip, op = (args.probe_root / (video + suffix) for suffix in ("_input.npy", "_output.npy"))
            metadata = json.loads((args.probe_root / (video + ".json")).read_text(encoding="utf-8"))
            calls = metadata.get("model_calls", [])
            if metadata.get("schema") != "engine_input_probe.v1" or not metadata.get("complete") or metadata.get("video_id") != video or metadata.get("center_frame") != center or len(calls) != 1:
                raise RuntimeError("Incomplete or mismatched captured window identity")
            call = calls[0]
            if call.get("input_frame") != center + 1 or call.get("triplet_frames") != [center - 1, center, center + 1]:
                raise RuntimeError("Captured model call does not match frozen window")
            x, captured = np.load(ip, allow_pickle=False), np.load(op, allow_pickle=False)
            if x.shape != (1, 9, 288, 512) or captured.shape != (1, 3, 288, 512) or any(a.dtype != np.float32 or not a.flags.c_contiguous or not np.isfinite(a).all() for a in (x, captured)):
                raise RuntimeError("Unexpected captured tensor shape/dtype/layout/values")
            input_sha = digest(x)
            if input_sha != call["model_input"]["sha256"] or digest(captured) != call["model_output"]["sha256"]:
                raise RuntimeError("Captured tensor payload SHA differs from probe record")
            row = {"video_id": video, "center_frame_zero_based": center, "input_file": file_id(ip, True), "captured_output_file": file_id(op, True), "input_payload_sha256": input_sha, "outputs": {}}
            first = {}
            for name, model in models.items():
                ys = []
                for repeat in range(2):
                    y = model.infer(x)
                    report["forward_count"] += 1
                    if y.shape != captured.shape or y.dtype != np.float32 or not np.isfinite(y).all() or digest(x) != input_sha:
                        raise RuntimeError("Invalid output or modified input")
                    ys.append(y.copy())
                row["outputs"][name] = {"sha256": [digest(y) for y in ys], "repeat_difference": difference(*ys), "captured_old_difference": difference(ys[0], captured)}
                first[name] = ys[0]
            row["old_new_difference"] = difference(first["old"], first["new"])
            report["windows"].append(row)
        if any(sha(getattr(args, name + "_engine")) != ENGINE_SHA[name] for name in ENGINE_SHA):
            raise RuntimeError("Engine changed during fixed-input replay")
        report["status"] = "completed"
    except BaseException as exc:
        report.update({"status": "failed", "error": repr(exc)})
        raise
    finally:
        write_json(target, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--run-task", type=Path)
    modes.add_argument("--replay-task", type=Path)
    for name in ("input", "probe-root", "old-engine", "new-engine", "output"):
        parser.add_argument("--" + name, type=Path, required=name == "output")
    options = parser.parse_args()
    required = ("input",) if options.run_task else ("probe_root", "old_engine", "new_engine")
    if any(getattr(options, name) is None for name in required):
        parser.error("Missing arguments for the selected mode: " + ", ".join(required))
    # Resolve before run_official changes cwd; never write bytecode into the frozen task.
    sys.dont_write_bytecode = True
    for name, value in vars(options).items():
        if isinstance(value, Path):
            setattr(options, name, value.resolve())
    run_official(options) if options.run_task else replay(options)
