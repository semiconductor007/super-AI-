"""Synthetic audit of the unchanged parent. No videos, GT, weights or model calls.

Runs selected original AST definitions to avoid importing the model stack.
The registration translation example is algebra, not a real SIFT/LK experiment.
"""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def definition(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    node = next(n for n in tree.body if getattr(n, "name", None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[name]


def bbox(mask):
    ys, xs = np.nonzero(mask)
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.runtime.resolve()
    paths = ["e03_events.py", "e03_e06_v001/solution.py", "contact_pair_v001/features.py",
             "contact_pair_v001/book.py", "z_auto_v001/streaming.py",
             "z_auto_v001/motion_math.py", "z_auto_v001/lk_registration.py",
             "z_auto_v001/solution.py", "z_auto_v001/engine.py"]
    report = dict(schema="generalization_contract_audit.v1", mode="synthetic_only",
                  source_sha256={p: digest(root / p) for p in paths},
                  real_video_reads=0, labels_read=0, weight_loads=0, model_forwards=0)

    # Use the real constructor; SIFT is a no-op because only mask geometry is audited.
    fake_sift = SimpleNamespace(detectAndCompute=lambda image, mask: ([], None))
    fake_cv = SimpleNamespace(SIFT_create=lambda **kwargs: fake_sift)
    kernel = definition(root / "z_auto_v001/streaming.py", "RegistrationKernel",
                        {"np": np, "cv2": fake_cv})
    table = np.zeros((13, 2), float)
    table[[0, 1, 4, 5]] = [[600, 300], [1200, 300], [600, 800], [1200, 800]]
    a = kernel(None, 0, table, {}).mask > 0
    b = kernel(None, 0, table * (2 / 3), {}).mask > 0
    report["registration_mask"] = dict(
        source="original RegistrationKernel.__init__; SIFT stubbed",
        equal_normalized_table=True, image_processing_grid=[960, 540],
        native_1920x1080_bbox=bbox(a), native_1280x720_bbox=bbox(b),
        mask_iou=float(np.logical_and(a, b).sum() / np.logical_or(a, b).sum()),
        equal_masks=bool(np.array_equal(a, b)),
        interpretation="Same normalized table produces different masks on the same resized grid.")
    assert not np.array_equal(a, b), "Parent changed: re-audit rather than updating expectation."

    apply = definition(root / "z_auto_v001/motion_math.py", "apply", {"np": np})
    # 20 native pixels at width 1280 become 15 pixels on the 960-wide grid.
    # Existing matching code multiplies the latter by two -> a 30-pixel translation.
    p = np.array([[640., 360.]])
    canonical_h = np.array([[1., 0., 30.], [0., 1., 0.], [0., 0., 1.]])
    scale = np.diag([1920 / 1280, 1080 / 720, 1.])
    correct_native_h = np.linalg.inv(scale) @ canonical_h @ scale
    old = apply(p, canonical_h)
    correct = apply(p, correct_native_h)
    report["registration_translation_algebra"] = dict(
        real_registration_run=False, native_dimensions=[1280, 720],
        actual_native_displacement=[20., 0.], parent_applied_point=old[0].tolist(),
        coordinate_consistent_point=correct[0].tolist(),
        error_px=float(np.linalg.norm(old - correct)))
    assert np.allclose(old - correct, [[10., 0.]])

    spec = importlib.util.spec_from_file_location("audit_frozen_e03", root / "e03_events.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    cfg = module.EventConfig(variant="R", change_threshold=12.)

    def probe(scale=1., fps=25., stride=1):
        rows = [dict(frame_id=i * stride, timestamp_sec=i * stride / fps,
                     x=300. * scale, y=y * scale, confidence=.9)
                for i, y in enumerate([200., 200.+8*stride, 200.+16*stride,
                                        200.+8*stride, 200.])]
        events, diagnostics = module.generate_events(rows, cfg)
        return dict(selected_frames=[e["frame_id"] for e in events],
                    gap_support_unavailable=diagnostics["gap_support_unavailable"],
                    center_scores=[c["score"] for c in diagnostics["centers"]])

    report["e03_spatial_units"] = dict(native_1080p=probe(), native_720p=probe(2/3),
        interpretation="Same normalized motion changes the pixel-valued R score; no accuracy claim.")
    report["e03_gap_boundary"] = dict(manifest_clock_25=probe(stride=2),
        container_clock_24_96=probe(fps=24.96, stride=2),
        interpretation="Exact .08s support gate and a rounded frame clock can disagree. "
                       "Changing the clock is not guaranteed output-equivalent; no FPS rejection is warranted.")
    assert report["e03_spatial_units"]["native_1080p"]["selected_frames"] == [2]
    assert report["e03_spatial_units"]["native_720p"]["selected_frames"] == []
    assert report["e03_gap_boundary"]["manifest_clock_25"]["selected_frames"] == [4]
    assert report["e03_gap_boundary"]["container_clock_24_96"]["selected_frames"] == []
    tree = ast.parse((root / "contact_pair_v001/features.py").read_text(encoding="utf8"))
    names = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == "NAMES" for t in n.targets))
    report["head_feature_contract"] = dict(count=len(names), names=names,
        upstream_policy_dependent=[s for s in names if s in
            ("e03_score", "e03_score_known", "b0_candidate", "e03_candidate", "z_candidate", "parent_selected")],
        model_loaded=False)
    report["result"] = "Historical assumptions reproduced; no candidate implementation or accuracy evaluation."
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf8", newline="\n") as output:
        output.write(json.dumps(report, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps({"output": str(args.output), "mask_iou": report["registration_mask"]["mask_iou"],
                      "synthetic_probes": 4, "real_videos": 0, "status": "completed"}))


if __name__ == "__main__":
    main()
