"""Reuse the fixed dense public15 SSH transport for this prepared two-arm job."""
from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PREVIOUS = ROOT / "experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py"
PREVIOUS_SHA = "a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059"


def main():
    if hashlib.sha256(PREVIOUS.read_bytes()).hexdigest() != PREVIOUS_SHA:
        raise ValueError("Frozen existing transport entry changed")
    spec = importlib.util.spec_from_file_location("masked_gap_previous_transport", PREVIOUS)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.EXP, previous.ROOT = EXP, ROOT
    previous.FIXED = {
        "server_base": "/mnt/storage/experiments/20261107_masked_gap_decision/server_batches/public15_v001",
        "verify_command": ["python", "-B", "code/server_gap_batch.py", "--bundle-root", ".",
                           "--output", "../deploy_plan_only"],
        "execute_command": ["python", "-u", "-B", "bundle/code/server_gap_batch.py", "--bundle-root", "bundle",
                            "--output", "runs/public15_v001", "--execute"],
        "status_paths": ["runs/public15_v001/batch_receipt.json"],
        "timeout_seconds": 1800,
    }
    return previous.main()


if __name__ == "__main__":
    main()
