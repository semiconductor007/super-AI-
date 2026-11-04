"""CPU-only line protocol. EOF exits; no CUDA initialization, training or retries."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
MAX_LINE_BYTES = 262144


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--mode", required=True, choices=("joint", "tcn"))
    ap.add_argument("--identity", required=True)
    args = ap.parse_args()
    protocol = sys.stdout
    def send(value):
        protocol.write(json.dumps(value, allow_nan=False, separators=(",", ":"))+"\n")
        protocol.flush()
    try:
        started = time.perf_counter()
        with redirect_stdout(sys.stderr):
            import torch
            if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
                raise RuntimeError("Worker must hide all CUDA devices")
            torch.set_num_threads(2)
            from participant.heads_runtime_v001.loader import CPUHeads
            heads = CPUHeads(Path(args.weights), args.mode)
            if torch.cuda.is_initialized():
                raise RuntimeError("CPU worker initialized CUDA")
        proc = Path("/proc/self/stat")
        start_ticks = int(proc.read_text().rsplit(") ", 1)[1].split()[19]) if proc.is_file() else None
        send(dict(kind="ready", pid=os.getpid(), worker_identity=args.identity, proc_start_ticks=start_ticks, info=heads.info,
                  startup_seconds=time.perf_counter()-started, threads=torch.get_num_threads(),
                  interop_threads=torch.get_num_interop_threads(), cpu_only=True))
        expected = 1
        while True:
            line = sys.stdin.buffer.readline(MAX_LINE_BYTES+1)
            if not line:
                send(dict(kind="closed", pid=os.getpid(), worker_identity=args.identity,
                          requests=expected-1, process_cpu_seconds=time.process_time()))
                return 0
            if len(line) > MAX_LINE_BYTES or not line.endswith(b"\n"):
                raise ValueError("Oversized or incomplete request")
            request = json.loads(line)
            if set(request) != {"id", "feature"} or type(request["id"]) is not int or request["id"] != expected:
                raise ValueError("Request identity/order differs")
            if set(request["feature"]) != {"sequence_2d", "summary_2d"}:
                raise ValueError("Unexpected feature fields")
            if torch.get_num_threads() != 2 or torch.cuda.is_initialized():
                raise RuntimeError("Worker CPU/thread contract changed")
            started = time.perf_counter()
            with redirect_stdout(sys.stderr):
                scores = heads(request["feature"])
            elapsed = time.perf_counter()-started
            send(dict(kind="result", id=expected, scores=scores, forward_seconds=elapsed))
            expected += 1
    except BaseException as error:
        traceback.print_exc(file=sys.stderr)
        send(dict(kind="error", error=type(error).__name__+": "+str(error)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
