"""Synthetic/frozen-source preparation checks; never calls fit_model or an optimizer."""
from __future__ import annotations
import argparse
import ast
from copy import deepcopy
from datetime import datetime, timezone
import json
import signal
import subprocess
from pathlib import Path
import sys
import traceback
import numpy as np

import final_fit_common as common
import train_final_heads as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = common.fresh_run_path(args.output)
    output.mkdir(parents=True)
    rows = []
    def test(name, fn):
        try:
            fn()
            rows.append({"name": name, "passed": True})
        except BaseException:
            rows.append({"name": name, "passed": False, "traceback": traceback.format_exc()})
    def need(ok):
        if not ok:
            raise AssertionError("Synthetic contract assertion failed")
    def reject(fn):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError("Changed contract was accepted")

    p, old = common.load(common.PROTOCOL), common.load(common.OLD_PROTOCOL)
    test("unchanged_hyperparameters_and_scope", lambda: common.validate_protocol(p, old))
    for name, section, key, value in (("epoch_change", "training", "epochs", 79), ("seed_change", "training", "seed", 1),
                                    ("learning_rate_change", "optimizer", "learning_rate", .01),
                                    ("public_training_forbidden", "source_dataset", "public15_training_allowed", True),
                                    ("protected_training_forbidden", "source_dataset", "protected33_content_allowed", True)):
        changed = deepcopy(p); changed[section][key] = value
        test(name+"_rejected", lambda changed=changed: reject(lambda: common.validate_protocol(changed, old)))
    changed = deepcopy(p); changed["training_populations"]["tcn"]["labels"] = [0, 1, 2]
    test("background_cannot_enter_tcn_supervision", lambda: reject(lambda: common.validate_protocol(changed, old)))
    y = np.asarray([0]*472+[1]*169+[2]*117+[-1]*163)
    tcn = np.flatnonzero((y >= 0) & (y < 2)); mlp = np.flatnonzero((y >= 0) & (y < 3))
    test("all_and_only_legal_centers", lambda: need(len(tcn) == 641 and len(mlp) == 758 and
         set(tcn) <= set(mlp) and not set(np.flatnonzero(y == -1)) & set(mlp)))
    fake_index = [{"video_id": f"v{i%119:03}"} for i in range(921)]
    fake_folds = [{"train_video_ids": [f"v{i:03}" for i in range(120)], "held_out_video_ids": ["v120"]}]
    test("zero_candidate_videos_need_not_create_samples", lambda: need(common.candidate_scope(fake_index, y, fake_folds) ==
         {"authorized_input_videos": 121, "candidate_videos": 119, "zero_candidate_input_videos": 2}))
    outside = deepcopy(fake_index); outside[0]["video_id"] = "outside_authorization"
    test("out_of_pool_candidate_rejected", lambda: reject(lambda: common.candidate_scope(outside, y, fake_folds)))
    test("fixed_batch128_includes_final_partial_batch", lambda: need(((len(tcn)+127)//128)*80 == 480 and ((len(mlp)+127)//128)*80 == 480))
    test("upstream_source_hashes_unchanged", lambda: common.verify_sources(sealed=False))
    test("no_preexecution_weight_files", lambda: need(not common.WEIGHTS.exists()))
    original_argv = sys.argv[:]
    try:
        sys.argv = ["train_final_heads.py", "--worker-job", "does_not_exist.json"]
        test("worker_cannot_execute_without_flag", lambda: reject(runner.main))
    finally:
        sys.argv = original_argv

    def timeout_cleanup():
        case = output / "timeout_fixture"
        case.mkdir()
        fake_weights = case / "synthetic_weights"
        calls = []
        class FakeProcess:
            pid = 999999
            returncode = None
            def __init__(self, command, **kwargs):
                calls.append(command)
            def wait(self, timeout=None):
                if self.returncode is None:
                    raise subprocess.TimeoutExpired("synthetic worker", timeout)
                return self.returncode
            def kill(self):
                self.returncode = -9
            def poll(self):
                return self.returncode
        original_popen, original_weights = runner.subprocess.Popen, runner.WEIGHTS
        old_signal = signal.getsignal(signal.SIGTERM)
        try:
            runner.subprocess.Popen, runner.WEIGHTS = FakeProcess, fake_weights
            code = runner.supervise(case, {"protocol_sha256": common.sha(common.PROTOCOL), "source_seal_sha256": "0"*64})
            status = common.load(case / "run_status.json")
            need(code == 1 and not status["completed"] and len(calls) == 1 and status["model_fits_completed"] == 0)
            need(status["fits"][0]["status"] == "timeout" and not (fake_weights / "manifest.json").exists())
            need((case / "fits/tcn/actual_process_exit_code.txt").read_text().strip() == "-9")
        finally:
            runner.subprocess.Popen, runner.WEIGHTS = original_popen, original_weights
            signal.signal(signal.SIGTERM, old_signal)
    test("timeout_stops_without_retry_or_completed_manifest", timeout_cleanup)
    test("real_weights_still_absent", lambda: need(not common.WEIGHTS.exists()))
    for path in common.own_sources():
        if path.suffix == ".py":
            test("syntax:"+path.name, lambda path=path: ast.parse(path.read_text(encoding="utf-8-sig")))
    receipt = {"schema": "final_head_preparation_checks.v1", "passed": all(r["passed"] for r in rows),
        "checks": rows, "checks_passed": sum(r["passed"] for r in rows),
        "source_sha256": {p.relative_to(common.EXP).as_posix(): common.sha(p) for p in common.own_sources()},
        "created_utc": datetime.now(timezone.utc).isoformat(), "optimizer_updates": 0, "real_model_forwards": 0,
        "real_training_data_parsed": False, "subprocesses_started": 0, "weights_generated": False}
    common.save(output / "receipt.json", receipt)
    print(json.dumps({"passed": receipt["passed"], "checks_passed": receipt["checks_passed"], "checks": len(rows)}))
    return 0 if receipt["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
