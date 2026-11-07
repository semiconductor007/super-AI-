"""Execute disjoint folds of the frozen trainer; no retry or aggregation policy."""
import argparse
import contextlib
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import sys
import time
import traceback


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--kind", choices=("dense", "window"), required=True)
    parser.add_argument("--prepared-plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--folds", required=True, help="Comma-separated disjoint fold IDs")
    args = parser.parse_args()
    trainer = Path(__file__).with_name("train_adapted.py")
    spec = importlib.util.spec_from_file_location("frozen_channel_trainer", trainer)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    plan = m.read(args.prepared_plan)
    assert plan["kind"] == args.kind and plan["configuration"] == m.TRAINING
    assert plan["dataset"] == m.relative(args.dataset / args.kind)
    for path, expected in plan["source_sha256"].items():
        assert m.sha(m.ROOT / path) == expected, "Frozen source changed: " + path
    requested = [int(value) for value in args.folds.split(",")]
    assert requested and len(set(requested)) == len(requested)
    assert set(requested) <= {f["fold_id"] for f in plan["folds"]}
    assert args.worker and Path(args.worker).name == args.worker
    worker = args.output / "workers" / args.worker
    worker.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(state="running", pid=os.getpid(), kind=args.kind, worker=args.worker,
        requested_folds=requested, completed_folds=[], command=sys.argv,
        started_utc=datetime.now(timezone.utc).isoformat(),
        prepared_plan_sha256=m.sha(args.prepared_plan), worker_source_sha256=m.sha(Path(__file__)))
    m.save(worker / "run_status.json", status)
    try:
        import torch
        torch.set_num_threads(m.TRAINING["threads"])
        torch.set_num_interop_threads(m.TRAINING["interop_threads"])
        _, _, index, windows, supervision, folds, sequence, summary = m.load_dataset(args.dataset, args.kind)
        by_id = {f["fold_id"]: f for f in folds}
        runtime = m.runtime_modules()
        receipts = []
        with (worker / "console.log").open("x", encoding="utf-8", buffering=1) as stream, contextlib.redirect_stdout(stream):
            for fid in requested:
                _, receipt = m.fit_fold(args.kind, sequence, summary, index, windows, supervision,
                    by_id[fid], args.output / f"folds/{fid:02d}", runtime)
                receipts.append(receipt)
                status["completed_folds"].append(fid)
                m.save(worker / "fit_receipts.json", receipts)
                m.save(worker / "run_status.json", status)
        status.update(state="completed", exit_code=0)
    except Exception:
        status.update(state="failed", exit_code=1, error=traceback.format_exc())
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        m.save(worker / "run_status.json", status)
        (worker / "exit_code.txt").write_text(str(status["exit_code"])+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
