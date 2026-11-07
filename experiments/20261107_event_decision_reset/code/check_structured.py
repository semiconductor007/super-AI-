"""Bounded enumeration/gradient checks for the event-set dynamic program."""
from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time
import traceback

import numpy as np
import torch


EXP = Path(__file__).resolve().parents[1]
SOURCE = EXP / "versions/v001/participant/pingpang/participant/event_set_v001/structured.py"


def enumerate_sets(scores, successors, labels=None, count=0):
    """Independent subset enumeration, limited to short check fixtures."""
    scores = np.asarray(scores, dtype=np.float64)
    n = len(scores)
    sets = []
    for mask in range(1 << n):
        selected = [i for i in range(n) if mask & (1 << i)]
        if any(b < successors[a] for a, b in zip(selected, selected[1:])):
            continue
        if labels is not None:
            if any(labels[i] == -2 for i in selected):
                continue
            if [int(labels[i]) for i in selected if labels[i] >= 0] != list(range(count)):
                continue
        sets.append((selected, float(scores[selected].sum())))
    if not sets:
        raise ValueError("No enumerated feasible set")
    maximum = max(value for _, value in sets)
    mass = np.asarray([np.exp(value - maximum) for _, value in sets])
    probabilities = mass / mass.sum()
    marginal = np.zeros(n)
    for probability, (selected, _) in zip(probabilities, sets):
        marginal[selected] += probability
    return maximum + float(np.log(mass.sum())), marginal, maximum


def main():
    started = time.perf_counter()
    spec = importlib.util.spec_from_file_location("event_set_structured_check", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = []

    def check(name, function):
        try:
            checks.append(dict(name=name, passed=True, details=function()))
        except Exception as error:
            checks.append(dict(name=name, passed=False, error=repr(error), traceback=traceback.format_exc()))

    def compare(scores, successors, labels=None, count=0, atol=1e-11):
        expected_z, expected_marginal, maximum = enumerate_sets(scores, successors, labels, count)
        actual_z, actual_marginal = module.partition(scores, successors, labels, count)
        np.testing.assert_allclose(actual_z, expected_z, atol=atol, rtol=1e-12)
        np.testing.assert_allclose(actual_marginal, expected_marginal, atol=atol, rtol=1e-12)
        if labels is None:
            chosen = module.map_decode(scores, successors)
            np.testing.assert_allclose(np.asarray(scores)[chosen].sum(), maximum, atol=atol, rtol=1e-12)
        return max(abs(actual_z - expected_z), float(np.max(np.abs(actual_marginal - expected_marginal), initial=0.)))

    def short_enumeration():
        rng = np.random.default_rng(20261107)
        errors = []
        for n in range(1, 9):
            for repeat in range(4):
                scores = rng.normal(0., 2., n)
                times = np.cumsum(rng.uniform(.015, .065, n))
                successors = np.searchsorted(times, times + .08 - 1e-9)
                errors.append(compare(scores, successors))
        scores = np.array([-.2, .7, -1.1, 1.2, .2])
        successors = np.array([2, 3, 4, 5, 5])
        errors.append(compare(scores, successors, np.array([0, 0, -2, 1, -1]), 2))
        return dict(unconstrained_cases=32, constrained_cases=1, maximum_error=max(errors))

    def required_unknown_and_forbidden():
        scores = np.array([.4, -.2, 2.3, -1.])
        successors = np.arange(1, 5)
        labels = np.array([-1, 0, -2, -1])
        error = compare(scores, successors, labels, 1)
        _, marginal = module.partition(scores, successors, labels, 1)
        np.testing.assert_allclose(marginal, [1. / (1. + np.exp(-.4)), 1., 0., 1. / (1. + np.exp(1.))],
                                   rtol=1e-12, atol=1e-12)
        # A three-member bag contributes one event, even without exclusion edges.
        _, bag_marginal = module.partition(np.array([.1, .2, .3]), np.array([1, 2, 3]), np.zeros(3, dtype=int), 1)
        np.testing.assert_allclose(bag_marginal.sum(), 1., rtol=1e-12, atol=1e-12)
        return dict(maximum_error=error, unknown_marginalized=True, forbidden_marginal=0.,
                    one_bag_expected_count=float(bag_marginal.sum()))

    def feasible_and_impossible_neighbors():
        compare(np.array([0., 0.]), np.array([1, 2]), np.array([0, 1]), 2)
        failures = 0
        for scores, successors, labels, count in [
            (np.array([0., 0.]), np.array([2, 2]), np.array([0, 1]), 2),
            (np.array([], dtype=float), np.array([], dtype=int), np.array([], dtype=int), 1),
        ]:
            try:
                module.partition(scores, successors, labels, count)
            except ValueError:
                failures += 1
        assert failures == 2, "Infeasible supervision must not be skipped"
        empty_z, empty_marginal = module.partition(np.array([]), np.array([], dtype=int))
        assert empty_z == 0. and len(empty_marginal) == 0
        assert module.map_decode(np.array([]), np.array([], dtype=int)) == []
        return dict(legal_neighbors_passed=True, infeasible_cases_raised=failures, empty_set_valid=True)

    def autograd_and_finite_difference():
        values = np.array([-.2, .7, -1.1, 1.2, .2])
        successors = np.array([2, 3, 4, 5, 5])
        labels = np.array([0, 0, -2, 1, -1])
        scores = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        loss = module.set_nll(scores, successors, labels, 2)
        (loss * 2.5).backward()
        actual = scores.grad.numpy() / 2.5
        _, all_marginal, _ = enumerate_sets(values, successors)
        _, legal_marginal, _ = enumerate_sets(values, successors, labels, 2)
        np.testing.assert_allclose(actual, all_marginal - legal_marginal, rtol=1e-11, atol=1e-11)
        numerical = []
        step = 1e-5
        for i in range(len(values)):
            after, before = values.copy(), values.copy()
            after[i] += step
            before[i] -= step
            a = enumerate_sets(after, successors)[0] - enumerate_sets(after, successors, labels, 2)[0]
            b = enumerate_sets(before, successors)[0] - enumerate_sets(before, successors, labels, 2)[0]
            numerical.append((a - b) / (2. * step))
        np.testing.assert_allclose(actual, numerical, rtol=1e-7, atol=1e-8)
        single = torch.tensor(values, dtype=torch.float32, requires_grad=True)
        single_loss = module.set_nll(single, successors, labels, 2)
        single_loss.backward()
        assert single_loss.dtype == single.grad.dtype == torch.float32
        assert torch.isfinite(single_loss) and torch.isfinite(single.grad).all()
        return dict(maximum_finite_difference_error=float(np.max(np.abs(actual - numerical))),
                    float32_dtype_preserved=True, upstream_gradient_multiplier_checked=True)

    def numerical_stability_and_map():
        scores = np.array([1000., -1000., 999., -999., 1.])
        successors = np.array([2, 2, 4, 4, 5])
        error = compare(scores, successors, atol=1e-10)
        error = max(error, compare(scores, successors, np.array([0, 0, 1, 1, -2]), 2, atol=1e-10))
        assert module.map_decode(np.zeros(3), np.array([1, 2, 3])) == []
        # The globally best two contacts outweigh a stronger single middle point.
        assert module.map_decode(np.array([2., 3., 2.]), np.array([2, 3, 3])) == [0, 2]
        return dict(maximum_error=error, extreme_scores_finite=True,
                    zero_score_tie="skip", global_two_vs_one_checked=True)

    def native_irregular_pts():
        pts = np.array([0., .031, .081, .106, .190, .231])
        successors = np.searchsorted(pts, pts + .08 - 1e-9)
        scores = np.array([.4, 1.2, .8, .1, 1.1, .7])
        error = compare(scores, successors)
        shifted = pts + 31.7
        np.testing.assert_array_equal(successors, np.searchsorted(shifted, shifted + .08 - 1e-9))
        chosen = module.map_decode(scores, successors)
        assert all(pts[b] - pts[a] >= .08 - 1e-9 for a, b in zip(chosen, chosen[1:]))
        return dict(pts_seconds=pts.tolist(), next_indices=successors.tolist(),
                    selected_indices=chosen, maximum_error=error, no_nominal_fps=True)

    check("short_sets_match_brute_force", short_enumeration)
    check("exactly_one_unknown_and_forbidden_semantics", required_unknown_and_forbidden)
    check("neighbor_feasibility_and_empty_inputs", feasible_and_impossible_neighbors)
    check("torch_gradient_matches_independent_enumeration", autograd_and_finite_difference)
    check("large_logits_and_global_map", numerical_stability_and_map)
    check("irregular_native_pts_and_origin_shift", native_irregular_pts)
    report = dict(passed=all(row["passed"] for row in checks), checks=checks,
                  source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                  check_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  elapsed_seconds=time.perf_counter() - started,
                  boundary="Synthetic short sequences only; no project labels, model fitting, scoring or SSH")
    output = EXP / "analysis/structured_checks_v001.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(dict(passed=report["passed"], checks=len(checks),
                         failed=[row["name"] for row in checks if not row["passed"]],
                         output=str(output)), ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
