"""Small numerical checks; reads no event labels and does not fit a classifier."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
import sys
import time
import traceback

import numpy as np


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE = EXP / "versions/v001/participant/pingpang/participant"
sys.path.insert(0, str(PACKAGE))

from masked_gap_v001.features import FEATURE_NAMES, extract
from masked_gap_v001.model import predict


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    started = time.perf_counter()
    paths = {
        "proposals": ROOT / "experiments/20261107_gap_contact_prototype/runs/gap_prototype_v001/proposals.jsonl",
        "videos": ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/videos.json",
        "observations": ROOT / "experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime/observations.jsonl",
        "development_allowlist": ROOT / "experiments/20261102_research_foundation/data/development_videos.json",
        "features_source": PACKAGE / "masked_gap_v001/features.py",
        "model_source": PACKAGE / "masked_gap_v001/model.py",
        "proposal_source": PACKAGE / "gap_contact_v001/proposal.py",
        "check_source": Path(__file__).resolve(),
    }
    allowed = set(json.loads(paths["development_allowlist"].read_text(encoding="utf-8"))["video_ids"])
    rows = [json.loads(line) for line in paths["proposals"].read_text(encoding="utf-8").splitlines()]
    assert {row["video_id"] for row in rows} <= allowed
    videos = {video["clip_id"]: video for video in
              json.loads(paths["videos"].read_text(encoding="utf-8"))["clips"]}
    observed = {}
    for line in paths["observations"].read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert row["video_id"] in allowed
        observed.setdefault(row["video_id"], []).append(row)
    samples = []
    for row in rows:
        gaps = {(g["left_frame"], g["right_frame"]): g for g in row["gaps"]}
        for candidate in row["candidates"]:
            gap = gaps[(candidate["left_frame"], candidate["right_frame"])]
            assert gap["accepted"]
            samples.append((videos[row["video_id"]], observed[row["video_id"]], candidate, gap))
    assert len(samples) == 116, len(samples)
    selected = [samples[int(i)] for i in np.linspace(0, len(samples) - 1, 8, dtype=int)]
    checks = []

    def check(name, function):
        try:
            checks.append(dict(name=name, passed=True, details=function()))
        except Exception as error:
            checks.append(dict(name=name, passed=False, error=repr(error), traceback=traceback.format_exc()))

    def finite_vectors():
        values = np.stack([extract(*sample) for sample in samples])
        assert len(FEATURE_NAMES) == len(set(FEATURE_NAMES)) == 33
        assert values.shape == (116, 33) and np.isfinite(values).all()
        return dict(candidates=116, dimensions=33, videos=len({s[0]["clip_id"] for s in samples}))

    def scale_invariance():
        errors = []
        for sample in selected:
            expected = extract(*sample)
            for factor in (.5, 2.):
                video, observations, candidate, gap = copy.deepcopy(sample)
                for key in ("width", "height"):
                    video[key] *= factor
                for row in observations:
                    for key in ("width", "height"):
                        if key in row:
                            row[key] *= factor
                    if row["detection"] is not None:
                        for key in ("x", "y"):
                            row["detection"][key] *= factor
                for key in ("x", "y"):
                    candidate[key] *= factor
                gap["predicted_xy"] = [value * factor for value in gap["predicted_xy"]]
                actual = extract(video, observations, candidate, gap)
                np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
                errors.append(float(np.max(np.abs(actual - expected))))
        return dict(samples=len(selected), factors=[.5, 2.], max_absolute_error=max(errors),
                    scope="Uniform image resizing; fixed native frames, support and contact fit time")

    def time_translation():
        errors = []
        for sample in selected:
            expected = extract(*sample)
            for offset in (-17.3, 1000.125):
                video, observations, candidate, gap = copy.deepcopy(sample)
                video["pts_seconds"] = [value + offset for value in video["pts_seconds"]]
                for source_gap in video.get("source_pts_gaps", []):
                    for key in ("before_pts_seconds", "after_pts_seconds"):
                        if key in source_gap:
                            source_gap[key] += offset
                for row in observations:
                    if row.get("native_pts_seconds") is not None:
                        row["native_pts_seconds"] += offset
                for key in ("pts_seconds", "tau_seconds"):
                    candidate[key] += offset
                gap["tau_seconds"] += offset
                gap["profile_delta_bic2_seconds"] = [value + offset for value in gap["profile_delta_bic2_seconds"]]
                actual = extract(video, observations, candidate, gap)
                np.testing.assert_allclose(actual, expected, rtol=1e-8, atol=1e-8)
                errors.append(float(np.max(np.abs(actual - expected))))
        return dict(samples=len(selected), offsets_seconds=[-17.3, 1000.125],
                    max_absolute_error=max(errors), absolute_tolerance=1e-8,
                    scope="Native-clock origin translation, not frame-rate robustness")

    def metadata_isolation():
        for sample in selected:
            expected = extract(*sample)
            video, observations, candidate, gap = copy.deepcopy(sample)
            video["clip_id"] = "changed-video-id"
            candidate["candidate_id"] = "changed-candidate-id"
            candidate["source"] = "changed-source-id"
            for item in [video, *observations, candidate, gap]:
                item.update(label="intentionally-conflicting-label", target=987654,
                            source_id="changed-source-id", source_group="changed-source-group",
                            ground_truth={"class": "conflicting", "frame": -999})
            for row in observations:
                row["video_id"] = "changed-video-id"
                if row["detection"] is not None:
                    row["detection"].update(label="conflicting", source_id="changed-source-id")
            np.testing.assert_array_equal(extract(video, observations, candidate, gap), expected)
        return dict(samples=len(selected), exact_equal=True,
                    scope="Injected labels/source IDs never enter the measurement features")

    def native_units():
        errors, jump_errors = [], []
        indexes = {name: i for i, name in enumerate(FEATURE_NAMES)}
        for video, observations, candidate, gap in selected:
            measured = {row["native_frame"]: row["detection"] for row in observations
                        if not row["center_is_padding"] and row["detection"] is not None}
            frames = gap["left_support_frames"] + gap["right_support_frames"]
            # Independent physical-time parameterization, centered exactly at fitted tau.
            dt = np.asarray(video["pts_seconds"])[frames] - candidate["tau_seconds"]
            matrix = np.column_stack([np.ones(len(dt)), dt, dt * dt, np.maximum(dt, 0.)])
            xy = np.asarray([[measured[f]["x"], measured[f]["y"]] for f in frames]) / video["height"]
            coefficient = np.linalg.lstsq(matrix, xy, rcond=None)[0]
            expected = np.concatenate([coefficient[1], coefficient[1] + coefficient[3], 2. * coefficient[2]])
            vector = extract(video, observations, candidate, gap)
            actual = vector[indexes["left_velocity_x"]:indexes["acceleration_y"] + 1]
            np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)
            jump = actual[2:4] - actual[:2]
            saved_jump = np.asarray(gap["velocity_jump_image_heights_per_second"])
            np.testing.assert_allclose(jump, saved_jump, rtol=1e-9, atol=1e-9)
            errors.append(float(np.max(np.abs(actual - expected))))
            jump_errors.append(float(np.max(np.abs(jump - saved_jump))))
        return dict(samples=len(selected), max_physical_fit_error=max(errors),
                    max_saved_proposal_jump_error=max(jump_errors),
                    velocity_unit="image heights / second", acceleration_unit="image heights / second squared",
                    scope="Both one-sided velocities evaluated at the same continuous fitted contact time")

    def numpy_export_formula():
        x = np.stack([extract(*sample) for sample in selected])
        rng = np.random.default_rng(20261107)
        weights = dict(feature_names=FEATURE_NAMES, mean=rng.normal(0., .1, 33).tolist(),
                       scale=rng.uniform(.5, 2., 33).tolist(),
                       coefficients=rng.normal(0., .2, (3, 33)).tolist(),
                       intercept=rng.normal(0., .1, 3).tolist())
        exported = json.loads(json.dumps(weights))
        logits, probabilities = predict(x, exported)
        # Fold normalization into raw-feature linear weights as an independent expression.
        coefficient = np.asarray(exported["coefficients"]) / np.asarray(exported["scale"])
        bias = np.asarray(exported["intercept"]) - coefficient @ np.asarray(exported["mean"])
        expected = np.stack([np.sum(x * row, axis=1) + intercept
                             for row, intercept in zip(coefficient, bias)], axis=1)
        np.testing.assert_allclose(logits, expected, rtol=1e-12, atol=1e-12)
        expected_exp = np.exp(expected - expected.max(axis=1, keepdims=True))
        expected_probabilities = expected_exp / expected_exp.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(probabilities, expected_probabilities, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(probabilities.sum(axis=1), np.ones(len(x)), rtol=1e-12, atol=1e-12)
        assert np.isfinite(probabilities).all() and np.all(probabilities >= 0.)
        single_logits, single_probabilities = predict(x[0], exported)
        np.testing.assert_allclose(single_logits, logits[0], rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(single_probabilities, probabilities[0], rtol=1e-12, atol=1e-12)
        return dict(samples=len(selected), classes=3,
                    max_logit_error=float(np.max(np.abs(logits - expected))),
                    max_probability_error=float(np.max(np.abs(probabilities - expected_probabilities))),
                    json_round_trip=True, weights="Fixed synthetic numerical fixture; no model training",
                    scope="Export schema/NumPy arithmetic only; not trained estimator export parity")

    check("natural_116_finite_33_dimensions", finite_vectors)
    check("uniform_image_scale_invariance", scale_invariance)
    check("native_time_origin_invariance", time_translation)
    check("labels_and_source_ids_isolated", metadata_isolation)
    check("same_contact_time_physical_velocity_units", native_units)
    check("numpy_export_linear_formula", numpy_export_formula)
    report = dict(passed=all(item["passed"] for item in checks), checks=checks,
                  inputs={key: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                          for key, path in paths.items()},
                  selected_candidate_ids=[sample[2]["candidate_id"] for sample in selected],
                  elapsed_seconds=time.perf_counter() - started,
                  boundary="No labels, scoring, training, protected33, mixed66 or SSH. Frozen proposals reused.")
    destination = EXP / "analysis/feature_checks_v001.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=report["passed"], checks=len(checks), output=str(destination),
                          failed=[item["name"] for item in checks if not item["passed"]]), ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
