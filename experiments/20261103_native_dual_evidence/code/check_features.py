"""Synthetic pure-feature checks; no real observations, labels or models."""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
PACKAGE = EXP / "versions/evidence_v001/participant/pingpang/participant/native_dual_features_v001"
CONTRACT = EXP / "data/feature_contract_v001.json"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def checks():
    sys.path.insert(0, str(PACKAGE.parent))
    from native_dual_features_v001.features import (extract_candidate, SLOT_CHANNELS, SUMMARY_NAMES,
        TARGET_OFFSETS_SECONDS, CONFIDENT_MINIMUM, MAX_SLOT_DISTANCE_SECONDS)
    report = []
    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        report.append({"name": name, "passed": True})
    def close(a, b, eps=1e-9):
        return len(a) == len(b) and all(abs(x-y) <= eps for x, y in zip(a, b))
    def flatten(result):
        return [v for row in result["sequence_2d"] for v in row] + result["summary_2d"]
    def obs(f, x=30., y=40., conf=.9, **extra):
        return {"frame_id": f, "x": x, "y": y, "conf": conf, **extra}
    i = {n: k for k, n in enumerate(SLOT_CHANNELS)}
    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    check("frozen_contract_names_shapes_constants", list(SLOT_CHANNELS) == contract["slot_channels"]
          and len(SUMMARY_NAMES) == 27 and len(SLOT_CHANNELS) == 23
          and list(TARGET_OFFSETS_SECONDS) == contract["time_grid"]["target_offsets_seconds"]
          and CONFIDENT_MINIMUM == .75 and MAX_SLOT_DISTANCE_SECONDS == .02)
    times = [.4 + f*.04 + (.003 if f % 2 else 0) for f in range(15)]
    observations = [obs(f, 100 + 40*t, 200 - 20*t, pts=t) for f, t in enumerate(times)]
    r = extract_candidate(observations, 7, times, 1000, 800)
    check("irregular_pts_exact_native_identity", r["status_2d"] == "available"
          and [s["native_frame"] for s in r["slots"]] == list(range(15)) and r["frame_offset_applied"] == 0)
    check("all_values_finite", all(math.isfinite(v) for v in flatten(r)))
    check("velocity_uses_actual_pts_not_nominal_rate", all(abs(row[i["vx_prev"]] - .04) < 1e-12
          and abs(row[i["vy_prev"]] + .025) < 1e-12 for row in r["sequence_2d"][1:]))
    check("constant_motion_zero_velocity_change", all(abs(row[i["delta_vx"]]) < 1e-12
          and abs(row[i["delta_vy"]]) < 1e-12 and row[i["turn_known"]] == 1 for row in r["sequence_2d"][1:-1]))
    scaled = extract_candidate([{**o, "x": o["x"]*2, "y": o["y"]*3} for o in observations], 7, times, 2000, 2400)
    check("image_dimension_scaling_consistency", close(flatten(r), flatten(scaled)))
    shifted = extract_candidate([{**o, "pts": o["pts"]+100} for o in observations], 7, [t+100 for t in times], 1000, 800)
    check("absolute_pts_offset_does_not_change_motion", close(flatten(r), flatten(shifted)))
    reordered = extract_candidate(list(reversed(observations)), 7, times, 1000, 800)
    check("observation_order_independence", flatten(r) == flatten(reordered)
          and r["slots"] == reordered["slots"])
    duplicated = extract_candidate(observations + [observations[7]], 7, times, 1000, 800)
    check("identical_observations_deduplicate", flatten(r) == flatten(duplicated))
    low = deepcopy(observations); low[7]["conf"] = .5
    lr = extract_candidate(low, 7, times, 1000, 800)
    check("low_confidence_center_is_retained", lr["status_2d"] == "available" and lr["masks"]["observed"][7]
          and not lr["masks"]["confident"][7] and lr["sequence_2d"][7][i["confidence"]] == .5)
    check("low_confidence_not_reliable_motion", not lr["masks"]["velocity_prev_known"][7]
          and not lr["masks"]["velocity_next_known"][7] and not lr["center_motion_reliable"])
    missing = extract_candidate([o for o in observations if o["frame_id"] != 8], 7, times, 1000, 800)
    check("missing_adjacent_slot_is_not_bridged", not missing["masks"]["velocity_next_known"][7]
          and not missing["masks"]["velocity_prev_known"][9] and missing["masks"]["velocity_prev_known"][7])
    check("missing_payload_has_masks_and_zeros", missing["sequence_2d"][8] == [0.] * 23
          and all(not mask[8] for mask in missing["masks"].values()))
    absent = extract_candidate([obs(0), obs(2), obs(3)], 1, [0., .04, .05, .08], 100, 100)
    check("nearby_frame_cannot_replace_missing_exact_center", absent["status_2d"] == "unavailable"
          and absent["slots"][7]["native_frame"] is None and not any(absent["masks"]["relative_position_known"]))
    conflict = extract_candidate(observations + [{**observations[7], "x": 999.}], 7, times, 1000, 800)
    check("conflicting_center_is_unavailable", conflict["reason"] == "conflicting_exact_center")
    earlier = extract_candidate([obs(0), obs(1), obs(2)], 0, [0., .03, .05], 100, 100)
    check("nearest_observation_tie_earlier_frame", earlier["slots"][8]["native_frame"] == 1)
    slot_tie = extract_candidate([obs(0), obs(1)], 0, [0., .06], 100, 100)
    check("physical_midpoint_tie_earlier_slot", slot_tie["slots"][8]["native_frame"] == 1
          and slot_tie["slots"][9]["native_frame"] is None)
    boundary = extract_candidate([obs(0), obs(1), obs(2)], 0, [0., .3, .300001], 100, 100)
    check("inclusive_20ms_assignment_bound", boundary["slots"][14]["native_frame"] == 1
          and boundary["diagnostics"]["outside_slots"] == 1)
    check("no_observation_reuse", len({s["native_frame"] for s in earlier["slots"] if s["observed"]})
          == sum(earlier["masks"]["observed"]))
    turn = extract_candidate([obs(0, x=0), obs(1, x=10), obs(2, x=5)], 1, [0., .04, .08], 100, 100)
    check("signed_turn_matches_hand_calculation", close([turn["sequence_2d"][7][i[n]] for n in ("vx_prev", "vx_next", "delta_vx")], [2.5, -1.25, -3.75]))
    check("coverage_summary_counts_without_training_gate", missing["summary_2d"][-4:] == [14/15, 14/15, 1., 6/7]
          and missing["training_eligibility_constructed"] is False)
    corrupt = [{**o, "pts": o["pts"] + .001} if o["frame_id"] == 3 else o for o in observations]
    check("wrong_pts_identity_unavailable", extract_candidate(corrupt, 7, times, 1000, 800)["reason"] == "observation_pts_identity_mismatch")
    check("nonincreasing_clock_unavailable", extract_candidate(observations, 7, [0.] * 15, 1000, 800)["reason"] == "nonincreasing_native_clock")
    check("nonfinite_clock_unavailable", extract_candidate([], 0, [float("nan")], 1000, 800)["status_2d"] == "unavailable")
    check("out_of_bounds_center_unavailable", extract_candidate([obs(0, x=100)], 0, [0.], 100, 100)["status_2d"] == "unavailable")
    metadata = extract_candidate([{**o, "parent_selected": 1, "source": "synthetic", "label": 99} for o in observations], 7, times, 1000, 800)
    check("upstream_decisions_and_labels_ignored", flatten(metadata) == flatten(r))
    for state in ({"status": "inferred", "source_ref": {"path": "synthetic", "record_id": "test"}},
                  {"status": "unavailable", "reason": "synthetic_missing_geometry"}):
        gr = extract_candidate(observations, 7, times, 1000, 800, state)
        check("geometry_" + state["status"] + "_does_not_change_2d", flatten(gr) == flatten(r)
              and gr["status_2d"] == "available" and gr["geometry_evidence"]["status"] == state["status"])
    check("geometry_default_is_not_attempted_not_failure", r["geometry_evidence"]["status"] == "not_attempted")
    try:
        extract_candidate(observations, 7, times, 1000, 800, {"status": "valid"})
    except ValueError:
        report.append({"name": "obsolete_geometry_valid_status_rejected", "passed": True})
    else:
        raise AssertionError("Old geometry valid state must not silently enter the new API")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=EXP / "runs/feature_checks_v001")
    a = p.parse_args()
    if a.output.exists():
        raise FileExistsError("Refuse to overwrite feature checks")
    a.output.mkdir(parents=True)
    sources = [Path(__file__), CONTRACT, PACKAGE / "features.py", PACKAGE / "__init__.py"]
    hashes = {f.relative_to(EXP).as_posix(): sha(f) for f in sources}
    start = time.perf_counter()
    status = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "command_argv": [sys.executable, "-B", str(Path(__file__).resolve()), *sys.argv[1:]],
              "source_sha256": hashes, "real_data_read": False, "model_calls": 0, "training_runs": 0}
    save(a.output / "start_receipt.json", status)
    save(a.output / "run_status.json", status)
    rc = 1
    try:
        result = checks()
        if hashes != {f.relative_to(EXP).as_posix(): sha(f) for f in sources}:
            raise RuntimeError("Sources changed during checks")
        save(a.output / "receipt.json", {"schema": "native_dual_feature_checks.v1", "passed": True,
             "checks_passed": len(result), "checks": result, "source_sha256": hashes,
             "elapsed_seconds": time.perf_counter() - start, "real_data_read": False,
             "model_calls": 0, "training_runs": 0})
        rc = 0
        status.update(status="passed", checks_passed=len(result), receipt_sha256=sha(a.output / "receipt.json"))
    except BaseException as exc:
        status.update(status="failed", error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc())
    finally:
        status.update(exit_code=rc, finished_at_utc=datetime.now(timezone.utc).isoformat(), elapsed_seconds=time.perf_counter()-start)
        save(a.output / "run_status.json", status)
        (a.output / "exit_code.txt").write_text(str(rc)+"\n", encoding="ascii")
        save(a.output / "console.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
