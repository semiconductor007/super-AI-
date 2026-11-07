"""Use the existing sealed-job transport for the frozen seven-arm comparison."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py"
PREVIOUS_SHA = "a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059"
FIXED = {
    "server_base": "/mnt/storage/experiments/20261107_confirmation33_fixed_comparison/server_batches/fixed33_v001",
    "verify_command": ["python", "-B", "code/run_fixed33_batch.py", "--bundle-root", ".",
                       "--output", "../deploy_plan_only"],
    "execute_command": ["python", "-u", "-B", "bundle/code/run_fixed33_batch.py", "--bundle-root", "bundle",
                        "--output", "runs/fixed33_v001", "--per-arm-seconds", "1800", "--execute"],
    "status_paths": ["runs/fixed33_v001/batch_receipt.json"],
    "timeout_seconds": 14400,
}


def main():
    if hashlib.sha256(PREVIOUS.read_bytes()).hexdigest() != PREVIOUS_SHA:
        raise ValueError("Existing frozen transport changed")
    spec = importlib.util.spec_from_file_location("fixed33_existing_transport", PREVIOUS)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.EXP, previous.ROOT, previous.FIXED = EXP, ROOT, FIXED
    return previous.main()


if __name__ == "__main__":
    main()
