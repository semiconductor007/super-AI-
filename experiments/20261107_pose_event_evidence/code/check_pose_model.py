"""Small synthetic checks for pose geometry, pooling and the fixed reject gate."""
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch


EXP = Path(__file__).resolve().parents[1]
PACKAGE = EXP / "versions/v001/participant/pingpang/participant/pose_event_v001"


def load(name):
    spec = importlib.util.spec_from_file_location("pose_check_" + name, PACKAGE / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    features, models = load("features"), load("model")
    torch.set_num_threads(2)
    row = dict(width=1280, height=720, ball=dict(x=633., y=283.))
    persons = []
    for i, score in enumerate((.96, .43, .03)):
        points = [[200. + i * 270. + j * 3., 90. + i * 15. + j * 11., 1000. + j]
                  for j in range(17)]
        persons.append(dict(box_xyxy=[170. + i * 270., 60. + i * 15.,
                                     320. + i * 270., 450. + i * 15.],
                            keypoints=points, keypoint_scores=[-.4 + j * .1 for j in range(17)], score=score))
    original, weights = features.person_features(row, persons)
    assert original.shape == (3, 57) and weights.shape == (3,)
    checks = dict(feature_dimensions_and_all_valid_people=True,
                  low_score_person_retained=bool(len(original) == len(persons) and weights[-1] > 0))

    moved_row, moved_people = deepcopy(row), deepcopy(persons)
    scale, dx, dy = 2.3, -71., 103.
    moved_row["width"] *= scale
    moved_row["height"] *= scale
    moved_row["ball"] = dict(x=row["ball"]["x"] * scale + dx, y=row["ball"]["y"] * scale + dy)
    for p in moved_people:
        b = p["box_xyxy"]
        p["box_xyxy"] = [b[0]*scale+dx, b[1]*scale+dy, b[2]*scale+dx, b[3]*scale+dy]
        for k in p["keypoints"]:
            k[0], k[1] = k[0]*scale+dx, k[1]*scale+dy
    transformed, moved_weights = features.person_features(moved_row, moved_people)
    np.testing.assert_allclose(transformed, original, rtol=2e-6, atol=2e-6)
    np.testing.assert_array_equal(moved_weights, weights)
    checks["uniform_scale_and_translation_invariance"] = True

    translated_row, translated_people = deepcopy(row), deepcopy(persons)
    translated_row["ball"]["x"] += dx
    translated_row["ball"]["y"] += dy
    for p in translated_people:
        p["box_xyxy"] = [v + (dx if i % 2 == 0 else dy) for i, v in enumerate(p["box_xyxy"])]
        for k in p["keypoints"]:
            k[0] += dx
            k[1] += dy
    translated, _ = features.person_features(translated_row, translated_people)
    np.testing.assert_allclose(translated, original, rtol=2e-6, atol=2e-6)
    assert translated_row["width"] == row["width"] and translated_row["height"] == row["height"]
    checks["translation_keeps_image_dimensions"] = True

    altered_v = deepcopy(persons)
    for p in altered_v:
        for j, k in enumerate(p["keypoints"]):
            k[2] = (float("nan"), float("inf"), -99999.)[j % 3]
    v_features, v_weights = features.person_features(row, altered_v)
    np.testing.assert_array_equal(v_features, original)
    np.testing.assert_array_equal(v_weights, weights)
    np.testing.assert_allclose(original[:, 8::3],
        np.sign(np.asarray([p["keypoint_scores"] for p in persons])) *
        np.log1p(np.abs(np.asarray([p["keypoint_scores"] for p in persons]))), rtol=1e-6, atol=1e-7)
    checks["keypoint_third_coordinate_ignored_separate_raw_score_used"] = True

    torch.manual_seed(20261103)
    pose = models.PoseEventModel(use_pose=True).eval()
    torch.manual_seed(20261103)
    trajectory_only = models.PoseEventModel(use_pose=False).eval()
    assert pose.state_dict().keys() == trajectory_only.state_dict().keys()
    assert all(torch.equal(value, trajectory_only.state_dict()[name]) for name, value in pose.state_dict().items())
    checks["both_arms_identical_parameters_given_same_seed"] = True
    trajectory = torch.arange(44, dtype=torch.float32).reshape(1, 44) / 44.
    padded, padded_weights = features.pad_persons([original], [weights])
    inputs = torch.from_numpy(padded), torch.from_numpy(padded_weights)
    with torch.inference_mode():
        actual = pose(trajectory, *inputs)
        permutation = [2, 0, 1]
        permuted = pose(trajectory, inputs[0][:, permutation], inputs[1][:, permutation])
    torch.testing.assert_close(actual, permuted, rtol=2e-6, atol=2e-6)
    checks["person_order_does_not_change_logits"] = True

    # Force positive encoded evidence to directly observe both pooling paths.
    pooled_inputs = []
    pooling_model = models.PoseEventModel(use_pose=True).eval()
    with torch.no_grad():
        pooling_model.person[0].weight.zero_()
        pooling_model.person[0].bias.fill_(1.)
    hook = pooling_model.head.register_forward_pre_hook(lambda _, args: pooled_inputs.append(args[0].clone()))
    with torch.inference_mode():
        pooling_model(trajectory, torch.zeros(1, 1, 57), torch.ones(1, 1))
        pooling_model(trajectory, torch.zeros(1, 1, 57), torch.full((1, 1), .1))
    hook.remove()
    torch.testing.assert_close(pooled_inputs[0][:, 16:28], torch.full((1, 12), .5))
    torch.testing.assert_close(pooled_inputs[1][:, 16:28], torch.full((1, 12), .1/1.1))
    torch.testing.assert_close(pooled_inputs[0][:, 28:], torch.ones(1, 12))
    torch.testing.assert_close(pooled_inputs[1][:, 28:], torch.full((1, 12), .1))
    checks["low_detection_score_scales_mean_and_max"] = True

    invalid = [deepcopy(persons[0]) for _ in range(3)]
    invalid[0]["box_xyxy"][2] = invalid[0]["box_xyxy"][0]
    invalid[1]["score"] = 0.
    invalid[2]["box_xyxy"][0] = float("nan")
    empty, empty_weights = features.person_features(row, [])
    invalid_features, invalid_weights = features.person_features(row, invalid)
    assert empty.shape == invalid_features.shape == (0, 57)
    assert empty_weights.shape == invalid_weights.shape == (0,)
    zeros, zero_weights = features.pad_persons([empty, invalid_features], [empty_weights, invalid_weights])
    has_pose = np.asarray([len(empty) > 0, len(invalid_features) > 0])
    assert not has_pose.any()
    with torch.inference_mode():
        pose_empty = pose(trajectory.repeat(2, 1), torch.from_numpy(zeros), torch.from_numpy(zero_weights))
        traj_empty = trajectory_only(trajectory.repeat(2, 1), torch.from_numpy(zeros), torch.from_numpy(zero_weights))
    torch.testing.assert_close(pose_empty, traj_empty, rtol=0, atol=0)
    assert not models.rejection_mask(np.asarray([[.005, .99, .005]] * 2), has_pose).any()
    gate_probabilities = np.asarray([[.1, .51, .39], [.1, .5, .4], [.05, .05, .9]])
    np.testing.assert_array_equal(models.rejection_mask(gate_probabilities, np.ones(3, dtype=bool)), [True, False, False])
    checks["empty_invalid_people_have_zero_visual_and_cannot_reject"] = True
    checks["gate_strictly_above_half_hit_probability_background_preserved"] = True

    paths = [Path(__file__), PACKAGE / "features.py", PACKAGE / "model.py"]
    report = dict(schema="pose_event_model_checks.v1", generated_utc=datetime.now(timezone.utc).isoformat(),
        passed=all(checks.values()), checks=checks, feature_dimensions=57,
        model_parameters=sum(p.numel() for p in pose.parameters()),
        maximum_transformation_difference=float(np.max(np.abs(transformed-original))),
        maximum_person_permutation_logit_difference=float((actual-permuted).abs().max()),
        source_sha256={p.relative_to(EXP).as_posix(): sha(p) for p in paths},
        scope="Synthetic geometry and model contract only; has_pose is computed from surviving valid persons.",
        operations=dict(synthetic_model_forwards=6, training_runs=0, scoring_runs=0,
                        dataset_reads=0, protected33_used=False, ssh=False))
    output = EXP / "analysis/model_checks_v001.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
