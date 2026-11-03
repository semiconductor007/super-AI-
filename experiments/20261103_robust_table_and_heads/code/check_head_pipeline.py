"""Small synthetic label/fold/mask boundary checks; zero optimizer updates."""
from __future__ import annotations
import argparse
import ast
from copy import deepcopy
from datetime import datetime, timezone
import inspect
import json
from pathlib import Path
import traceback
import numpy as np

import build_head_dataset as builder
import train_2d_heads as trainer
from participant.candidate_heads_2d_v001.normalization import fit_statistics, transform, VALIDITY
from participant.candidate_heads_2d_v001.inference import deletion_flags


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    checks = []
    def test(name, fn):
        try:
            fn()
            checks.append({"name": name, "passed": True})
        except BaseException:
            checks.append({"name": name, "passed": False, "traceback": traceback.format_exc()})
    def need(value):
        if not value:
            raise AssertionError("Synthetic assertion failed")
    def rejects(fn):
        try:
            fn()
        except (ValueError, KeyError):
            return
        raise AssertionError("Malformed input was accepted")

    x = np.zeros((2, 15, 23), dtype=np.float64)
    x[0, 7, [0, 1, 7]] = 1
    x[1, 7, [0, 1, 7]] = 1
    x[:, 7, 2] = [.8, .9]
    x[:, 7, 5] = [2., 4.]
    x[:, 7, 6] = 10
    x[:, :, 15] = 99999.  # Invalid motion payload must never contaminate statistics.
    stats = fit_statistics(x, "tcn")
    test("training_valid_slots_only_mean_and_std", lambda: need(stats["mean"][5] == 3 and stats["scale"][5] == 1 and stats["valid_counts"][5] == 2))
    test("constant_and_empty_channels", lambda: need(stats["scale"][6] == 1 and stats["valid_counts"][15] == 0 and stats["mean"][15] == 0 and stats["scale"][15] == 1))
    z = transform(x, stats, "tcn")
    test("missing_payload_reset_after_normalization", lambda: need(np.all(z[:, :, 15] == 0) and np.all(z[:, 0, 5] == 0)))
    test("observed_confidence_masks_unchanged", lambda: need(np.array_equal(z[:, 7, 2], np.asarray([.8, .9], dtype=np.float32)) and np.array_equal(z[..., 0], x[..., 0])))
    test("float32_transform", lambda: need(z.dtype == np.float32 and z[0, 7, 5] == -1 and z[1, 7, 5] == 1))
    before = json.dumps(stats, sort_keys=True)
    hold = x.copy(); hold[:, 7, 5] = 1000000
    transform(hold, stats, "tcn")
    test("heldout_transform_cannot_mutate_training_statistics", lambda: need(json.dumps(stats, sort_keys=True) == before))
    summary = np.concatenate([x[:, 7], np.asarray([[1., .5, .25, .75]]*2)], axis=1)
    mz = transform(summary, fit_statistics(summary, "mlp"), "mlp")
    test("coverage_fractions_not_fitted_or_changed", lambda: need(np.array_equal(mz[:, 23:], summary[:, 23:])))
    bad = x.copy(); bad[0, 7, 0] = .5
    test("fractional_mask_rejected", lambda: rejects(lambda: fit_statistics(bad, "tcn")))
    bad2 = x.copy(); bad2[0, 7, 5] = np.nan
    test("nonfinite_input_rejected", lambda: rejects(lambda: fit_statistics(bad2, "tcn")))
    test("wrong_model_normalizer_rejected", lambda: rejects(lambda: transform(summary, stats, "mlp")))
    flags = deletion_flags(np.asarray([[.5, .5], [.1, .9], [.1, .9], [.7, .3]]),
                           np.asarray([[.1, .1, .8], [.2, .4, .4], [.1, .8, .1], [.1, .8, .1]]))
    test("strict_hit_only_ties_and_background_retained", lambda: need(flags["tcn_delete"].tolist() == [False, True, True, False] and flags["mlp_delete"].tolist() == [False, False, True, True] and flags["joint_delete"].tolist() == [False, False, True, False]))
    test("invalid_probability_rejected", lambda: rejects(lambda: deletion_flags(np.asarray([[.9, .9]]), np.asarray([[.2, .3, .5]]))))
    test("excluded_qualifications_never_background", lambda: need(all(builder.QUALIFICATIONS[k] == -1 for k in ("reserved_boundary", "excluded_unknown_center", "excluded_table_racket_overlap"))))
    groups = {f"v{i:03}": f"g{i%10:02}" for i in range(121)}
    folds = [{"fold_id": i, "held_out_family": g, "train_video_ids": sorted(v for v in groups if groups[v] != g),
              "held_out_video_ids": sorted(v for v in groups if groups[v] == g)} for i, g in enumerate(sorted(set(groups.values())))]
    test("whole_source_folds_positive", lambda: builder.validate_folds(folds, groups))
    badfolds = deepcopy(folds); badfolds[0]["train_video_ids"].append(badfolds[0]["held_out_video_ids"][0])
    test("same_source_train_heldout_overlap_rejected", lambda: rejects(lambda: builder.validate_folds(badfolds, groups)))
    badfolds2 = deepcopy(folds); badfolds2[1]["held_out_family"] = badfolds2[0]["held_out_family"]
    test("duplicate_family_fold_rejected", lambda: rejects(lambda: builder.validate_folds(badfolds2, groups)))
    tree = ast.parse(inspect.getsource(trainer.fit_model))
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    test("fit_interface_has_no_holdout_or_dataset_access", lambda: need(list(inspect.signature(trainer.fit_model).parameters) == ["training_x", "training_y", "kind", "protocol", "epoch_log"] and not names & {"inputs", "dataset", "heldout", "holdout", "held_out_rows"}))
    test("unchanged_model_architecture_bytes", lambda: need(builder.sha(builder.PACKAGE / "models.py") == "dfcd7f3aa8267347aae2afba248b3e095193af89ec1fb493fa77e8e1c7961e97"))
    protocol = builder.load(builder.PROTOCOL)
    test("frozen_protocol_identity_and_no_search", lambda: need(builder.sha(builder.PROTOCOL) == builder.PROTOCOL_SHA and protocol["training"]["epochs"] == 80 and protocol["splits"]["fits"] == 20 and not protocol["training"]["validation_checkpoint_selection"] and not protocol["training"]["final_full121_fit"]))
    test("normalizer_mapping_matches_protocol", lambda: need({str(k): v for k, v in VALIDITY.items()} == protocol["normalization"]["normalize_channels_with_validity_mask_index"]))
    for p in builder.own_sources():
        if p.suffix == ".py":
            test("syntax:"+p.name, lambda p=p: ast.parse(p.read_text(encoding="utf-8-sig")))
    receipt = {"schema": "candidate_head_pipeline_synthetic.v1", "passed": all(r["passed"] for r in checks),
               "checks": checks, "checks_passed": sum(r["passed"] for r in checks),
               "sources_sha256": {p.relative_to(builder.EXP).as_posix(): builder.sha(p) for p in builder.own_sources()},
               "created_utc": datetime.now(timezone.utc).isoformat(), "optimizer_updates": 0,
               "real_features_or_labels_read": False, "torch_model_imports": 0, "server_connections": 0}
    builder.save(a.output / "receipt.json", receipt)
    print(json.dumps({"passed": receipt["passed"], "checks": len(checks), "checks_passed": receipt["checks_passed"]}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
