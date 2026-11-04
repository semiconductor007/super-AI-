"""Bounded CPU microprofile of unchanged frozen heads; no labels or event score."""
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
OLD = WORK / "experiments/20261103_heads_runtime_and_3d"
sys.path.insert(0, str(OLD / "versions/heads_runtime_v001/participant/pingpang"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    doc = dict(schema="head_threads_microprofile.v1", started_utc=datetime.now(timezone.utc).isoformat(),
               python=sys.executable, training_runs=0, scoring_runs=0, gpu_calls=0, labels_read=False,
               samples_policy="First 32 sealed authorized-development feature rows, ABBA twice; no data-dependent selection",
               blocks=[], head_forwards=0, passed=False)
    started = time.perf_counter()
    import numpy as np
    import torch
    import participant.heads_runtime_v001.loader as loader
    path = WORK / "experiments/20261103_native_dual_evidence/runs/features_2d_v001/features_2d.npz"
    assert sha(path) == "cf46a903bcedfc9ba508930fae9a4a30070899fd0353fd15fa73b39ee44534d3"
    data = np.load(path, allow_pickle=False)
    features = [dict(sequence_2d=data["sequence_2d"][i].tolist(), summary_2d=data["summary_2d"][i].tolist()) for i in range(32)]
    original = torch.get_num_threads()
    doc.update(torch_version=torch.__version__, original_threads=original, interop_threads=torch.get_num_interop_threads(),
               features_sha256=sha(path), source_sha256=sha(Path(loader.__file__)), comparison_atol=1e-7, comparison_rtol=1e-6)
    original_context = loader.cpu_threads
    costs = {}
    @contextmanager
    def measured_context(module):
        previous = module.get_num_threads()
        t0 = time.perf_counter()
        if previous != 2:
            module.set_num_threads(2)
        t1 = time.perf_counter()
        try:
            yield
        finally:
            t2 = time.perf_counter()
            if module.get_num_threads() != previous:
                module.set_num_threads(previous)
            t3 = time.perf_counter()
            costs["enter_seconds"] += t1-t0
            costs["inside_seconds"] += t2-t1
            costs["restore_seconds"] += t3-t2
            costs["contexts"] += 1
    reference = None
    try:
        heads = loader.CPUHeads(OLD / "weights/final_v001", "joint")
        doc["load_seconds"] = heads.info["preparation_seconds"]
        loader.cpu_threads = measured_context
        for index, mode in enumerate(["current", "fixed_two", "fixed_two", "current"] * 2):
            torch.set_num_threads(original if mode == "current" else 2)
            costs = dict(enter_seconds=0., inside_seconds=0., restore_seconds=0., contexts=0)
            t0 = time.perf_counter()
            outputs = [heads(f) for f in features]
            elapsed = time.perf_counter()-t0
            doc["head_forwards"] += 64
            if reference is None:
                reference = outputs
            for left, right in zip(reference, outputs):
                for key in ("tcn_scores", "mlp_scores"):
                    assert np.allclose(left[key], right[key], atol=1e-7, rtol=1e-6)
                for key in ("tcn_delete", "mlp_delete", "joint_delete"):
                    assert left[key] is right[key]
            doc["blocks"].append(dict(index=index, mode=mode, elapsed_seconds=elapsed, **costs))
        doc["passed"] = True
    finally:
        loader.cpu_threads = original_context
        torch.set_num_threads(original)
        doc.update(elapsed_seconds=time.perf_counter()-started, parent_threads_restored=torch.get_num_threads()==original,
                   finished_utc=datetime.now(timezone.utc).isoformat(), checker_sha256=sha(Path(__file__)))
        (args.output / "receipt.json").write_text(json.dumps(doc, indent=2)+"\n", encoding="utf-8")
        print(json.dumps(doc, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
