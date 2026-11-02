"""Synthetic-only checks for candidate_type_v001.linear; no dataset access."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path
import platform
import time
import unittest
from unittest import mock

import numpy as np


HERE = Path(__file__).resolve().parents[1]
SOURCE = HERE / "versions/type_v001/participant/pingpang/participant/candidate_type_v001/linear.py"
PROTOCOL = HERE / "analysis/type_protocol_v001.json"
spec = importlib.util.spec_from_file_location("synthetic_candidate_linear", SOURCE)
linear = importlib.util.module_from_spec(spec)
spec.loader.exec_module(linear)


def toy():
    return (np.array([[-2., -1., 3.], [-1., -2., 3.], [2., -1., 3.],
                      [1., -2., 3.], [0., 2., 3.], [0., 3., 3.]], dtype=np.float64),
            np.array([0, 0, 1, 1, 2, 2], dtype=np.int64))


class LinearChecks(unittest.TestCase):
    def test_protocol_values_match(self):
        protocol = json.loads(PROTOCOL.read_text(encoding="utf-8-sig"))
        self.assertEqual(dict(linear.CONFIG), protocol["model"])
        self.assertEqual(list(linear.CLASSES), protocol["labels"]["classes"])

    def test_analytic_gradient_matches_central_differences(self):
        z = np.array([[-1.2, .4], [1.7, -.3], [.2, 1.1], [0., -.8]], dtype=np.float64)
        y = np.array([0, 1, 2, 0], dtype=np.int64)
        sw = np.array([2., 1., 3., 2.], dtype=np.float64)
        w = np.array([[.2, -.5, .1], [-.3, .7, .4]], dtype=np.float64)
        b = np.array([.15, -.2, .05], dtype=np.float64)
        _, gw, gb = linear._loss_and_gradient(z, y, sw, w, b, .01)
        h = 1e-6
        for parameter, analytic in ((w, gw), (b, gb)):
            numeric = np.empty_like(parameter)
            for index in np.ndindex(parameter.shape):
                before = parameter[index]
                parameter[index] = before + h
                plus = linear._loss_and_gradient(z, y, sw, w, b, .01)[0]
                parameter[index] = before - h
                minus = linear._loss_and_gradient(z, y, sw, w, b, .01)[0]
                parameter[index] = before
                numeric[index] = (plus - minus) / (2. * h)
            np.testing.assert_allclose(analytic, numeric, rtol=1e-7, atol=2e-9)

    def test_l2_applies_only_to_weights(self):
        z, y = toy()
        w = np.arange(9, dtype=np.float64).reshape(3, 3) / 10.
        b = np.array([-.7, .1, .8])
        a = linear._loss_and_gradient(z, y, np.ones(len(y)), w, b, 0.)
        c = linear._loss_and_gradient(z, y, np.ones(len(y)), w, b, .01)
        self.assertAlmostEqual(c[0] - a[0], .005 * np.sum(w * w), places=14)
        np.testing.assert_allclose(c[1] - a[1], .01 * w, atol=1e-16)
        np.testing.assert_array_equal(c[2], a[2])

    def test_deterministic_and_inputs_unchanged(self):
        x, y = toy()
        x_before, y_before = x.copy(), y.copy()
        first, first_d = linear.fit(x, y)
        second, second_d = linear.fit(x, y)
        self.assertEqual(first, second)
        self.assertEqual(first_d, second_d)
        np.testing.assert_array_equal(x, x_before)
        np.testing.assert_array_equal(y, y_before)
        self.assertLess(first_d["final_training_objective"], first_d["initial_training_objective"])

    def test_train_only_standardization_and_predict_no_refit(self):
        x, y = toy()
        model, _ = linear.fit(x, y)
        expected_scale = x.std(axis=0, ddof=0)
        expected_scale[expected_scale < 1e-6] = 1.
        np.testing.assert_array_equal(model["mean"], x.mean(axis=0))
        np.testing.assert_array_equal(model["scale"], expected_scale)
        before = copy.deepcopy(model)
        heldout = np.array([[900., -600., 12.], [3., 4., 3.]])
        batch = linear.predict_scores(model, heldout)
        separate = np.vstack([linear.predict_scores(model, row[None, :]) for row in heldout])
        np.testing.assert_allclose(batch, separate, atol=1e-15, rtol=1e-14)
        self.assertEqual(model, before)
        normalized = (heldout - np.array(model["mean"])) / np.array(model["scale"])
        logits = normalized @ np.array(model["weights"]) + np.array(model["bias"])
        logits -= logits.max(axis=1, keepdims=True)
        expected = np.exp(logits); expected /= expected.sum(axis=1, keepdims=True)
        np.testing.assert_array_equal(batch, expected)

    def test_constant_small_and_boundary_std(self):
        _, y = toy()
        x = np.column_stack([np.full(6, 7.), np.tile([-1e-7, 1e-7], 3),
                             np.tile([-1e-6, 1e-6], 3)])
        model, diagnostic = linear.fit(x, y)
        self.assertEqual(model["scale"][:2], [1., 1.])
        self.assertEqual(model["scale"][2], x.std(axis=0)[2])
        self.assertEqual(diagnostic["constant_or_small_std_feature_count"], 2)
        np.testing.assert_array_equal(np.array(model["weights"])[0], np.zeros(3))
        self.assertTrue(np.isfinite(linear.predict_scores(model, x)).all())

    def test_inverse_counts_use_training_labels_only(self):
        x = np.zeros((7, 2), dtype=np.float64)
        y = np.array([0, 0, 0, 0, 1, 1, 2], dtype=np.int64)
        model, diagnostic = linear.fit(x, y)
        self.assertEqual(model["training_sample_count"], 7)
        self.assertEqual(model["training_class_counts"], [4, 2, 1])
        self.assertEqual(diagnostic["training_class_counts"], [4, 2, 1])
        weights = np.array(model["training_class_weights"])
        np.testing.assert_array_equal(weights, 7. / (3. * np.array([4., 2., 1.])))
        np.testing.assert_allclose(weights * [4, 2, 1], np.full(3, 7. / 3.), atol=1e-15)

    def test_exactly_400_updates_and_zero_initialization(self):
        x, y = toy()
        seen = []
        objective = linear._loss_and_gradient
        def track(z, targets, sample_weight, weights, bias, l2):
            seen.append((weights.copy(), bias.copy()))
            return objective(z, targets, sample_weight, weights, bias, l2)
        with mock.patch.object(linear, "_loss_and_gradient", side_effect=track):
            model, diagnostic = linear.fit(x, y)
        self.assertEqual(len(seen), 402)
        for w, b in seen[:2]:
            np.testing.assert_array_equal(w, np.zeros_like(w))
            np.testing.assert_array_equal(b, np.zeros_like(b))
        np.testing.assert_array_equal(seen[-1][0], model["weights"])
        np.testing.assert_array_equal(seen[-1][1], model["bias"])
        self.assertEqual(model["completed_steps"], 400)
        self.assertEqual(diagnostic["checkpoint"], "fixed_final_step")

    def test_three_classes_required(self):
        x, y = toy()
        for missing in (0, 1, 2):
            keep = y != missing
            with self.subTest(missing=missing), self.assertRaises(ValueError):
                linear.fit(x[keep], y[keep])

    def test_invalid_training_inputs_rejected(self):
        x, y = toy()
        bad = [(x[:, 0], y), (np.empty((0, 3)), np.array([], dtype=np.int64)),
               (np.empty((6, 0)), y), (x, y[:3]), (x, y.astype(float)),
               (x, y.astype(bool)), (x, np.array([-1, 0, 1, 1, 2, 2])),
               (x, np.array([0, 0, 1, 1, 2, 3])), (x, y[:, None]),
               (x.astype(str), y), (x.astype(complex), y), (x.astype(bool), y),
               ([[1., 2.], [3.]], np.array([0, 1])),
               (np.where(np.arange(x.size).reshape(x.shape) == 0, np.nan, x), y),
               (np.where(np.arange(x.size).reshape(x.shape) == 0, np.inf, x), y)]
        for index, (bad_x, bad_y) in enumerate(bad):
            with self.subTest(index=index), self.assertRaises(ValueError):
                linear.fit(bad_x, bad_y)

    def test_frozen_configuration_and_unknown_keys(self):
        x, y = toy()
        for config in ({"steps": 399}, {"learning_rate": .01}, {"l2_weights_only": .02},
                       {"steps": 400.}, {"seed": 0}, {"validation_data": object()}, [],
                       {"scores_are_calibrated_event_probabilities": 0}):
            with self.subTest(config=config), self.assertRaises(ValueError):
                linear.fit(x, y, config)
        a, _ = linear.fit(x, y, dict(linear.CONFIG))
        b, _ = linear.fit(x, y, {"steps": 400})
        self.assertEqual(a, b)

    def test_json_roundtrip_gives_identical_scores(self):
        x, y = toy()
        model, diagnostic = linear.fit(x, y)
        recovered = json.loads(json.dumps(model, allow_nan=False))
        json.dumps(diagnostic, allow_nan=False)
        np.testing.assert_array_equal(linear.predict_scores(model, x),
                                      linear.predict_scores(recovered, x))
        self.assertEqual(recovered["classes"], ["table_contact", "racket_hit", "background"])

    def test_stable_softmax_extreme_logits_and_empty_batch(self):
        x, y = toy()
        model, _ = linear.fit(x, y)
        model["weights"] = np.zeros((3, 3)).tolist()
        model["bias"] = [1000., 0., -1000.]
        scores = linear.predict_scores(model, x)
        np.testing.assert_array_equal(scores, np.tile([1., 0., 0.], (6, 1)))
        model["bias"] = [10000., 10000., 10000.]
        np.testing.assert_array_equal(linear.predict_scores(model, x), np.full((6, 3), 1. / 3.))
        empty = linear.predict_scores(model, np.empty((0, 3)))
        self.assertEqual(empty.shape, (0, 3))
        self.assertEqual(empty.dtype, np.float64)

    def test_prediction_input_and_model_validation(self):
        x, y = toy()
        model, _ = linear.fit(x, y)
        for invalid_x in (np.ones((2, 2)), x[:, 0], np.full((1, 3), np.nan), x.astype(str)):
            with self.subTest(input_shape=np.shape(invalid_x)), self.assertRaises(ValueError):
                linear.predict_scores(model, invalid_x)
        changes = {"classes": ["racket_hit", "table_contact", "background"],
                   "numerical_version": "unknown", "feature_count": True,
                   "mean": [0., 0.], "scale": [1., 0., 1.],
                   "weights": [[np.inf] * 3] * 3, "bias": [True, False, True]}
        for key, value in changes.items():
            changed = copy.deepcopy(model); changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                linear.predict_scores(changed, x)

    def test_training_has_no_validation_or_file_access(self):
        x, y = toy()
        self.assertEqual(list(inspect.signature(linear.fit).parameters), ["X", "y", "config"])
        with mock.patch("builtins.open", side_effect=AssertionError("No file reads in fit")), \
             mock.patch.object(Path, "open", side_effect=AssertionError("No path reads in fit")), \
             mock.patch.object(np, "load", side_effect=AssertionError("No datasets in fit")):
            model, diagnostic = linear.fit(x, y)
            scores = linear.predict_scores(model, x)
        self.assertEqual(diagnostic["validation_samples_accessed"], 0)
        self.assertTrue(np.isfinite(scores).all())
        with self.assertRaises(TypeError):
            linear.fit(x, y, validation_data=object())

    def test_float64_scores_are_normalized(self):
        x, y = toy()
        model, _ = linear.fit(x.astype(np.float32), y)
        scores = linear.predict_scores(model, x.astype(np.float32))
        self.assertEqual(scores.dtype, np.float64)
        self.assertTrue(np.all((scores >= 0.) & (scores <= 1.)))
        np.testing.assert_allclose(scores.sum(axis=1), 1., atol=4. * np.finfo(np.float64).eps, rtol=0.)

    def test_45_feature_contract(self):
        x, y = toy()
        x45 = np.tile(x, (1, 15))
        model, diagnostic = linear.fit(x45, y)
        self.assertEqual(model["feature_count"], 45)
        self.assertEqual(np.shape(model["weights"]), (45, 3))
        self.assertEqual(linear.predict_scores(model, x45).shape, (6, 3))
        self.assertEqual(diagnostic["training_sample_count"], 6)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Never overwrite a synthetic receipt")
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(LinearChecks)
    names = [test.id() for test in suite]
    start = time.perf_counter()
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    receipt = {
        "schema": "candidate-type-linear-synthetic-checks-v001",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "passed": result.wasSuccessful(), "tests_run": result.testsRun,
        "tests": names, "failures": [(test.id(), detail) for test, detail in result.failures],
        "errors": [(test.id(), detail) for test, detail in result.errors],
        "linear_sha256": sha(SOURCE), "test_code_sha256": sha(Path(__file__)),
        "protocol_sha256": sha(PROTOCOL), "numerical_version": linear.NUMERICAL_VERSION,
        "python": platform.python_version(), "numpy": np.__version__,
        "wall_seconds": time.perf_counter() - start,
        "synthetic_only": True, "real_dataset_reads": 0, "real_model_fits": 0,
        "gpu_calls": 0, "ssh_calls": 0,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(receipt, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    raise SystemExit(0 if result.wasSuccessful() else 1)


if __name__ == "__main__":
    main()
