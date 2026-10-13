"""Check capture bookkeeping using synthetic inputs, without model/GPU imports."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from capture_heatmaps import _check_hash, _sha256, capture_video
from shape_diagnostics import analyze_heatmap


class SyntheticDetector:
    """This fixture is not the official detector and proves no model accuracy."""

    def __init__(self):
        self._infer = self.infer

    def reset(self):
        pass

    @staticmethod
    def infer(inp):
        heat = np.zeros((1, 3, 288, 512), dtype=np.float32)
        # Unequal disconnected peaks expose any accidental component selection.
        heat[0, 1, 100, 120] = np.float32(0.81234567)
        heat[0, 1, 100, 140] = np.float32(0.92345678)
        return heat

    def detect(self, rgb, orig_w, orig_h):
        heat = self._infer(np.zeros((1, 9, 288, 512), dtype=np.float32))[0, 1]
        ys, xs = np.nonzero(heat > 0.7)
        weights = heat[ys, xs].astype(np.float64)
        return {"x": float((xs * weights).sum() / weights.sum()) * orig_w / 512,
                "y": float((ys * weights).sum() / weights.sum()) * orig_h / 288,
                "conf": float(weights.max())}


class CaptureChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.video = {"video_id": "synthetic", "angle": "fixture", "n_frames": 3,
                      "width": 16, "height": 12}
        self.detector = SyntheticDetector()
        self.original_infer = self.detector._infer

    def tearDown(self):
        self.temp.cleanup()

    def frames(self, ids):
        for fid in ids:
            yield fid, np.zeros((12, 16, 3), dtype=np.uint8)

    def capture(self, ids, gt=None):
        return capture_video(self.video, self.root, self.root, self.detector, gt or [], 1,
                             lambda *args: self.frames(ids), lambda v: v)

    def test_alignment_precision_and_unchanged_detection(self):
        gt = [{"video_id": "synthetic", "frame_id": 2, "valid": True}]
        summary = self.capture([0, 1, 2], gt)
        rows = [json.loads(line) for line in (self.root / "synthetic/diagnostics.jsonl").read_text().splitlines()]
        self.assertEqual([r["heat_target_frame_id"] for r in rows], [0, 0, 1])
        self.assertEqual([r["gt_valid_nearby_pm1"] for r in rows], [False, False, True])
        self.assertTrue(rows[0]["center_frame_is_padding"])
        self.assertIs(self.detector._infer, self.original_infer)
        for row in rows:
            expected = self.detector.detect(None, 16, 12)
            self.assertEqual(row["official_detection"], expected)
            self.assertEqual(row["component_count"], 2)
            self.assertNotEqual(row["official_detection"]["x"], row["selected_by_peak"]["orig_centroid_x"])
        saved = np.load(self.root / "synthetic/heatmaps/input_000002.npy", allow_pickle=False)
        self.assertEqual(saved.dtype, np.float32)
        np.testing.assert_array_equal(saved, SyntheticDetector.infer(None)[0, 1])
        self.assertEqual(summary["frames_read"], 3)
        self.assertFalse(list(self.root.rglob("predictions.jsonl")))

    def test_existing_video_output_rejected(self):
        self.capture([0, 1, 2])
        before = (self.root / "synthetic/diagnostics.jsonl").read_bytes()
        with self.assertRaises(FileExistsError):
            self.capture([0, 1, 2])
        self.assertEqual((self.root / "synthetic/diagnostics.jsonl").read_bytes(), before)

    def test_short_decode_fails_and_restores_wrapper(self):
        with self.assertRaisesRegex(RuntimeError, "decoded 2 != manifest 3"):
            self.capture([0, 1])
        self.assertIs(self.detector._infer, self.original_infer)

    def test_missing_frame_id_fails(self):
        with self.assertRaisesRegex(RuntimeError, "frame sequence/count mismatch"):
            self.capture([0, 2])
        self.assertIs(self.detector._infer, self.original_infer)

    def test_excess_frames_fail(self):
        with self.assertRaisesRegex(RuntimeError, "frame sequence/count mismatch"):
            self.capture([0, 1, 2, 3])

    def test_inference_error_restores_wrapper(self):
        def failing_infer(inp):
            raise RuntimeError("synthetic inference failure")
        self.detector._infer = failing_infer
        with self.assertRaisesRegex(RuntimeError, "synthetic inference failure"):
            self.capture([0, 1, 2])
        self.assertIs(self.detector._infer, failing_infer)

    def test_frozen_hash_mismatch_rejected(self):
        source = self.root / "source.txt"
        source.write_bytes(b"frozen")
        expected = _sha256(source)
        _check_hash(source, expected)
        source.write_bytes(b"changed")
        with self.assertRaisesRegex(RuntimeError, "SHA256 mismatch"):
            _check_hash(source, expected)

    def test_empty_heat_and_original_coordinate_scaling(self):
        self.assertEqual(analyze_heatmap(np.zeros((288, 512)))["component_count"], 0)
        heat = np.zeros((288, 512))
        heat[100, 120] = 0.9
        row = analyze_heatmap(heat, orig_width=1920, orig_height=1080)["components"][0]
        self.assertEqual(row["orig_centroid_x"], 450.0)
        self.assertEqual(row["orig_centroid_y"], 375.0)

    def test_main_rejects_existing_output_before_loading_gpu(self):
        command = [sys.executable, "-B", str(Path(__file__).with_name("capture_heatmaps.py")),
                   "--project-root", str(self.root / "missing_project"),
                   "--input-root", str(self.root / "missing_input"),
                   "--manifest", str(self.root / "missing_manifest.json"),
                   "--onnx", str(self.root / "missing_model.onnx"), "--output", str(self.root)]
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("refusing to reuse existing output", result.stderr)
        self.assertNotIn("ModuleNotFoundError", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
