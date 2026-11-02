"""Load the existing engine without building or performing model inference."""
import argparse
import hashlib
import json
from pathlib import Path
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.project.resolve()))
    from core.trt import expected_engine_path, TrtModel
    weights = a.project / "participant/weights/ball.onnx"
    expected = expected_engine_path(a.cache, weights).resolve()
    frozen = (a.cache / "8.6.1/NVIDIA GeForce RTX 4090/ball-85e496496855.engine").resolve()
    if expected != frozen:
        raise ValueError("Actual TensorRT/GPU/model cache key differs from the frozen engine")
    if hashlib.sha256(expected.read_bytes()).hexdigest() != "ac4ab1c4aab9fcb348c678dd7e8451af1c1f7aee173166e3540cde277432b40a":
        raise ValueError("Existing engine SHA mismatch")
    model = TrtModel(expected)  # Direct load only; never call load_or_build.
    if model.context is None:
        raise ValueError("Engine execution context creation failed")
    print(json.dumps({"load_successful": True, "engine": str(expected),
                      "input_shape": model.input_shape, "output_shape": model.output_shape,
                      "model_inference_calls": 0, "engine_builds": 0}))


if __name__ == "__main__":
    main()
