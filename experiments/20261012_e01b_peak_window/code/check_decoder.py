"""CPU decoder checks, including E01's previously frozen regression suite."""
from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "participant/pingpang"))
import numpy as np
from participant.ball_detector import IN_H, IN_W
from participant.ball_detector_e01 import BallDetectorE01, extract_candidates
from participant.ball_detector_e01b import BallDetectorE01b, decode_peak_window, PEAK_RADIUS
from participant.solution import Solution as BaselineSolution
from participant.solution_e01b import Solution


class PeakWindowChecks(unittest.TestCase):
    def test_asymmetric_tail_is_excluded_but_region_is_fixed(self):
        heat = np.zeros((12, 20), np.float32)
        heat[5, 3:13] = 0.8
        heat[5, 3] = 0.95
        baseline = extract_candidates(heat, 20, 12)[0]
        local = decode_peak_window(heat, 20, 12)
        self.assertGreater(baseline.x, 7)
        self.assertAlmostEqual(local.x, (3 * 0.95 + 4 * 0.8 + 5 * 0.8) / 2.55, places=6)
        for key in ["conf", "mass", "area", "first_pixel"]:
            self.assertEqual(getattr(baseline, key), getattr(local, key))

    def test_disconnected_pixels_in_window_cannot_enter_center(self):
        heat = np.zeros((8, 8), np.float32)
        heat[3, 3] = 0.95
        heat[3, 5] = 0.9
        point = decode_peak_window(heat, 8, 8)
        self.assertEqual((point.x, point.y, point.area), (3, 3, 1))

    def test_peak_tie_first_raster_pixel_in_selected_region(self):
        heat = np.zeros((5, 12), np.float32)
        heat[2, 1:10] = 0.8
        heat[2, 1] = heat[2, 9] = 0.95
        self.assertLess(decode_peak_window(heat, 12, 5).x, 3)

    def test_clipped_border_and_image_scaling(self):
        heat = np.zeros((5, 5), np.float32)
        heat[0, :4] = [0.99, 0.8, 0.8, 0.8]
        p = decode_peak_window(heat, 50, 25)
        self.assertAlmostEqual(p.x, 10 * 2.4 / 2.59, places=6)
        self.assertEqual(p.y, 0)
        self.assertEqual(PEAK_RADIUS, 2)

    def test_small_region_matches_region_centroid(self):
        heat = np.zeros((8, 8), np.float32)
        heat[3:5, 3:5] = [[0.95, 0.8], [0.85, 0.9]]
        old, new = extract_candidates(heat, 80, 40)[0], decode_peak_window(heat, 80, 40)
        self.assertAlmostEqual(old.x, new.x)
        self.assertAlmostEqual(old.y, new.y)

    def test_strict_threshold_empty_and_invalid(self):
        heat = np.array([[0.7]], np.float32)
        self.assertIsNone(decode_peak_window(heat, 1, 1))
        with self.assertRaises(ValueError):
            decode_peak_window(np.array([[np.nan]]), 1, 1)

    def test_middle_channel_and_inputs_reset_unchanged(self):
        output = np.zeros((1, 3, IN_H, IN_W), np.float32)
        output[0, 0, 5, 5] = output[0, 2, 7, 7] = 1
        output[0, 1, 20, 30] = 0.9
        captured = [[], []]
        def inference(index):
            def call(inp):
                captured[index].append(inp.copy())
                return output
            return call
        detectors = [BallDetectorE01(inference(0), "unused"), BallDetectorE01b(inference(1), "unused")]
        for value in [10, 50, 90]:
            for det in detectors:
                p = det.detect(np.full((10, 20, 3), value, np.uint8), IN_W, IN_H)
                self.assertEqual((p["x"], p["y"]), (30, 20))
        for det in detectors:
            det.reset()
            det.detect(np.zeros((10, 20, 3), np.uint8), IN_W, IN_H)
        for a, b in zip(*captured):
            np.testing.assert_array_equal(a, b)

    def test_prepare_reuses_model_and_event_methods_are_inherited(self):
        calls = []
        def infer(inp):
            calls.append(inp.copy())
            return np.zeros((1, 3, IN_H, IN_W), np.float32)
        trt = ModuleType("core.trt")
        trt.load_or_build = lambda *_a, **_k: (SimpleNamespace(infer=infer), "loaded")
        context = SimpleNamespace(output_dir="unused", info={})
        solution = Solution()
        with patch.dict(sys.modules, {"core.trt": trt}), patch("participant.solution.Path.exists", return_value=True):
            solution.prepare(context)
        self.assertIsInstance(solution.det, BallDetectorE01b)
        self.assertEqual(len(calls), 1)
        for method in ["reset", "process_frame", "finish_video"]:
            self.assertIs(getattr(Solution, method), getattr(BaselineSolution, method))


if __name__ == "__main__":
    spec = importlib.util.spec_from_file_location("e01_checks", ROOT / "experiments/20261012_e01_components/code/check_decoder.py")
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    suite = unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(previous),
                               unittest.defaultTestLoader.loadTestsFromTestCase(PeakWindowChecks)])
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(not result.wasSuccessful())
