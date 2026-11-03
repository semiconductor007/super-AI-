"""Small CPU synthetic structure/gradient checks; no fitting or project data.

Each execution creates a fresh run directory and records code hashes and the
exact command before importing torch or executing any synthetic check.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
PACKAGE = EXP / "versions/heads_v001/participant/pingpang/participant/dual_event_heads_v001"
SOURCES = [Path(__file__), *(PACKAGE / name for name in ("__init__.py", "models.py", "losses.py"))]
SEED = 20261103


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def run_checks():
    import torch
    sys.path.insert(0, str(PACKAGE.parent))
    from dual_event_heads_v001 import (CONTACT_CLASSES, THREE_CLASSES,
        TemporalContactHead, ThreeClassMLP, prepare_interval_targets, interval_nll)

    torch.set_num_threads(2)
    torch.backends.mkldnn.enabled = False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    checks = []

    def check(name, condition, evidence=None):
        if not bool(condition):
            raise AssertionError(name)
        checks.append({"name": name, "passed": True, "evidence": evidence})

    def rejects(name, function):
        try:
            function()
        except ValueError as error:
            checks.append({"name": name, "passed": True, "rejection": str(error)})
        else:
            raise AssertionError(f"Did not reject {name}")

    def event(name, cls, start, end, **extra):
        return {"event_id": name, "class_index": cls,
                "frame_interval": [start, end], **extra}

    def count(model):
        return sum(parameter.numel() for parameter in model.parameters())

    check("explicit_unified_class_order", CONTACT_CLASSES == ("table_contact", "racket_hit")
          and THREE_CLASSES == ("table_contact", "racket_hit", "background"))
    tcn30, mlp30 = TemporalContactHead(30), ThreeClassMLP(30)
    check("old_architecture_parameter_counts", (count(tcn30), count(mlp30)) == (10370, 2179),
          {"tcn_input30": count(tcn30), "mlp_input30": count(mlp30)})
    tcn, mlp = TemporalContactHead(5), ThreeClassMLP(45)
    check("configurable_input_dimension_counts", (count(tcn), count(mlp)) == (9570, 3139),
          {"tcn_input5": count(tcn), "mlp_input45": count(mlp), "dimensions_are_synthetic_only": True})
    rejects("nonpositive_input_dim_rejected", lambda: TemporalContactHead(0))
    rejects("bool_input_dim_rejected", lambda: ThreeClassMLP(True))

    x = torch.randn(19, 5)
    check("tcn_frame_axis_preserved", tuple(tcn(x).shape) == (19, 2))
    batch = torch.stack((x, x * 0.5), dim=0)
    with torch.no_grad():
        batched = tcn(batch)
        independent = torch.stack([tcn(row) for row in batch])
    check("tcn_batch_independence", batched.shape == (2, 19, 2)
          and torch.allclose(batched, independent, atol=1e-6, rtol=1e-6))
    rejects("transposed_feature_axis_rejected", lambda: tcn(x.T))
    rejects("integer_features_rejected", lambda: tcn(torch.ones(19, 5, dtype=torch.long)))
    rejects("nonfinite_features_rejected", lambda: tcn(torch.full((19, 5), float("nan"))))

    # An exact gradient-support check distinguishes the time axis, symmetric
    # context, and dilation receptive field. It performs no optimizer update.
    rf_head = TemporalContactHead(2).double()
    with torch.no_grad():
        for p in rf_head.parameters():
            p.fill_(0.02)
    rf_x = torch.ones(25, 2, dtype=torch.float64, requires_grad=True)
    rf_head(rf_x)[12, 0].backward()
    support = torch.nonzero(rf_x.grad.abs().sum(dim=1) > 0).flatten().tolist()
    check("tcn_symmetric_fifteen_step_receptive_field", support == list(range(5, 20)),
          {"center_row": 12, "gradient_support_rows": support,
           "future_context_used": True, "causal": False})

    mx = torch.randn(2, 11, 45, requires_grad=True)
    my = mlp(mx)
    check("mlp_leading_axes_preserved", tuple(my.shape) == (2, 11, 3))
    with torch.no_grad():
        changed = mx.detach().clone()
        changed[0, 4] += 10
        baseline, modified = mlp(mx.detach()), mlp(changed)
        retain = torch.ones(2, 11, dtype=torch.bool)
        retain[0, 4] = False
        check("mlp_rows_do_not_mix", torch.equal(baseline[retain], modified[retain]))
    torch.nn.functional.cross_entropy(my.reshape(-1, 3), torch.arange(22) % 3).backward()
    check("mlp_finite_nonzero_gradients", torch.isfinite(mx.grad).all()
          and mx.grad.abs().sum() > 0 and all(p.grad is not None and torch.isfinite(p.grad).all()
                                            for p in mlp.parameters()))

    # Conditional interval has two legal possibilities; its masked central row
    # is deliberately extreme. The expected loss is -log(mean(.8,.4)).
    logits = torch.tensor([[0., 0.], [math.log(.8), math.log(.2)],
                           [80., -80.], [math.log(.4), math.log(.6)], [0., 0.]],
                          dtype=torch.float64, requires_grad=True)
    targets = prepare_interval_targets([event("contact", 0, 1, 3)],
                                       [True, True, False, True, True])
    check("interval_keeps_all_legal_rows_without_midpoint", targets["groups"][0]["assignments"] == [[1], [3]])
    loss = interval_nll(logits, targets)
    check("interval_uniform_marginal_probability", abs(loss.item() + math.log(.6)) < 1e-12)
    loss.backward()
    check("masked_and_unlabelled_rows_have_zero_logit_gradient",
          torch.equal(logits.grad[[0, 2, 4]], torch.zeros(3, 2, dtype=torch.float64))
          and bool((logits.grad[[1, 3]].abs().sum(dim=1) > 0).all()))
    modified_logits = logits.detach().clone()
    modified_logits[2] = torch.tensor([-80., 80.])
    check("masked_row_values_do_not_affect_loss", torch.equal(interval_nll(modified_logits, targets), loss.detach()))
    rejects("interval_logit_axis_swap_rejected", lambda: interval_nll(logits.T, targets))

    overlapping = prepare_interval_targets([event("a", 0, 1, 2), event("b", 1, 1, 2)], [True] * 4)
    check("overlapping_events_use_distinct_compatible_assignments",
          overlapping["groups"][0]["assignments"] == [[1, 2], [2, 1]])
    ol = torch.tensor([[0., 0.], [math.log(.8), math.log(.2)],
                       [math.log(.3), math.log(.7)], [0., 0.]], dtype=torch.float64)
    expected = -math.log((.8 * .7 + .3 * .2) / 2) / 2
    check("overlap_marginal_matches_joint_hand_calculation", abs(interval_nll(ol, overlapping).item() - expected) < 1e-12)
    impossible = prepare_interval_targets([event("a", 0, 1, 1), event("b", 1, 1, 1)], [True] * 3)
    check("conflicting_singleton_events_excluded_not_forced", impossible["supervised_event_count"] == 0
          and len(impossible["excluded"]) == 2
          and all(e["reason"] == "no_distinct_ordered_legal_assignment" for e in impossible["excluded"]))
    rejects("all_conflicting_supervision_refused", lambda: interval_nll(torch.zeros(3, 2), impossible))
    no_observation = prepare_interval_targets([event("unknown_or_missing", 0, 1, 2),
                                               event("ineligible", 1, 3, 3, eligible=False)],
                                              [True, False, False, True])
    check("unknown_missing_and_ineligible_are_excluded", no_observation["groups"] == []
          and {e["reason"] for e in no_observation["excluded"]} == {
              "no_legal_observed_supervised_frame", "event_ineligible"})
    rejects("all_excluded_supervision_refused", lambda: interval_nll(torch.zeros(4, 2), no_observation))
    rejects("out_of_axis_interval_rejected", lambda: prepare_interval_targets([event("bad", 0, 1, 8)], [True] * 4))
    rejects("non_boolean_mask_rejected", lambda: prepare_interval_targets([event("bad", 0, 1, 2)], [1] * 4))
    rejects("assignment_limit_refused_without_truncating", lambda: prepare_interval_targets(
        [event("a", 0, 0, 3), event("b", 1, 0, 3)], [True] * 4, max_assignments=4))
    altered = deepcopy(targets)
    altered["groups"][0]["assignments"] = [[2]]
    rejects("illegal_assignment_rejected_at_loss_boundary", lambda: interval_nll(logits.detach(), altered))

    # End-to-end differentiation of fresh TCN logits through the interval loss.
    # No fitting, optimizer, train/validation data or real labels are involved.
    tx = torch.randn(19, 5, requires_grad=True)
    tt = prepare_interval_targets([event("landing", 0, 7, 9), event("hit", 1, 13, 14)], [True] * 19)
    tl = interval_nll(tcn(tx), tt)
    tl.backward()
    check("tcn_interval_loss_finite_gradients", torch.isfinite(tl) and torch.isfinite(tx.grad).all()
          and tx.grad.abs().sum() > 0 and all(p.grad is not None and torch.isfinite(p.grad).all()
                                            for p in tcn.parameters()))
    return {"checks": checks, "checks_passed": len(checks),
            "environment": {"python": platform.python_version(), "executable": sys.executable,
                            "torch": torch.__version__, "cuda_build": torch.version.cuda,
                            "device": "cpu", "threads": torch.get_num_threads(),
                            "mkldnn_enabled": torch.backends.mkldnn.enabled},
            "parameter_counts": {"TCN_D30": 10370, "MLP_D30": 2179, "TCN_D5_synthetic": 9570, "MLP_D45_synthetic": 3139}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=EXP / "runs/head_checks_v001")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Check run directory already exists; refuse overwrite")
    args.output.mkdir(parents=True)
    start = time.perf_counter()
    hashes = {path.relative_to(EXP).as_posix(): sha(path) for path in SOURCES}
    command = [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]]
    start_receipt = {
        "schema": "dual_head_structure_checks_start.v1", "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_sha256": hashes, "command_argv": command, "cwd": str(Path.cwd()), "seed": SEED,
        "scope": "Random synthetic CPU forwards and analytic/backward checks only; no fitting or real data.",
        "old_tcn_classes": ["racket_hit", "landing"], "new_tcn_classes": ["table_contact", "racket_hit"],
        "new_mlp_classes": ["table_contact", "racket_hit", "background"],
        "class_order_changed_for_fresh_training": True, "old_weights_loaded": False,
        "feature_dimensions_and_time_window_frozen": False,
    }
    save(args.output / "start_receipt.json", start_receipt)
    save(args.output / "command.json", {"argv": command, "cwd": str(Path.cwd())})
    status = {"status": "running", "started_at_utc": start_receipt["started_at_utc"],
              "training_runs": 0, "optimizer_updates": 0, "real_model_inference_calls": 0,
              "old_weights_loaded": False, "project_data_read": False}
    save(args.output / "run_status.json", status)
    exit_code = 1
    try:
        result = run_checks()
        after = {path.relative_to(EXP).as_posix(): sha(path) for path in SOURCES}
        if hashes != after:
            raise RuntimeError("Check sources changed during execution")
        receipt = {"schema": "dual_head_structure_checks.v1", "passed": True,
                   **result, "source_sha256": hashes, "source_hashes_unchanged": True,
                   "start_receipt_sha256": sha(args.output / "start_receipt.json"),
                   "elapsed_seconds": time.perf_counter() - start,
                   "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                   "training_runs": 0, "optimizer_updates": 0, "old_weights_loaded": False,
                   "real_data_read": False, "runtime_integrated": False}
        save(args.output / "receipt.json", receipt)
        status.update(status="passed", checks_passed=result["checks_passed"],
                      receipt_sha256=sha(args.output / "receipt.json"))
        exit_code = 0
    except BaseException as error:
        status.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        status.update(exit_code=exit_code, finished_at_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.perf_counter() - start)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(exit_code) + "\n", encoding="ascii")
        (args.output / "console.log").write_text(json.dumps(status, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
