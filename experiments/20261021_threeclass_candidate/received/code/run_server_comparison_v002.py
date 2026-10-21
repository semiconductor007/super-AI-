"""Serial GPU comparison in the delivered isolated copy; no shared-tree edits."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "versions/v001/participant"
TASK = RUNTIME / "pingpang"
BASE = "participant.contact_position_v001.solution:Solution"
NEW = "participant.ds_unified_v001.solution:ThreeClassSolution"

def now():
    return datetime.now().astimezone().isoformat()

def read(p):
    return json.loads(Path(p).read_text())

def save(p, data):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def idle():
    result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError("GPU unavailable: "+result.stderr+result.stdout)
    # Idle check before each arm, never terminate another task.
    if result.stdout.strip():
        raise RuntimeError("Another GPU process is active; defer this run")
    rows = []
    for p in Path("/proc").glob("[0-9]*"):
        try:
            cmd = (p/"cmdline").read_bytes().split(b"\0")
            if int(p.name) == os.getpid() or not cmd:
                continue
            exe = Path(cmd[0].decode(errors="replace")).name
            if "python" not in exe:
                continue
            names = [Path(s.decode(errors="replace")).name for s in cmd[1:] if s]
            if any("jupyter" in s or "ipykernel" in s or "tensorboard" in s for s in names):
                continue
            rows.append(dict(pid=int(p.name), executable=exe, script=names[0] if names else None))
        except (OSError, ValueError):
            pass
    if rows:
        raise RuntimeError("Other Python work found: "+json.dumps(rows))

def descendants(parent):
    allowed = {parent}
    pairs = []
    for p in Path('/proc').glob('[0-9]*'):
        try:
            pp = int(next(s.split()[1] for s in (p/'status').read_text().splitlines() if s.startswith('PPid:')))
            pairs.append((int(p.name), pp))
        except (OSError, ValueError, StopIteration):
            pass
    for _ in range(16):
        new = {pid for pid, pp in pairs if pp in allowed}
        if new <= allowed:
            break
        allowed |= new
    return allowed


def call(argv, out, cwd=TASK, monitor=False):
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.pop("SOLUTION", None)
    env["PYTHONPATH"] = str(cwd)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    started = time.perf_counter()
    receipt = dict(argv=[str(a) for a in argv], cwd=str(cwd), exit_code=None,
                   resource_checks=0, concurrent_gpu_evidence=[])
    process = None
    try:
        with out.open("x") as f:
            process = subprocess.Popen([str(a) for a in argv], cwd=cwd, env=env,
                                       stdout=f, stderr=subprocess.STDOUT)
            while True:
                try:
                    receipt["exit_code"] = process.wait(timeout=5)
                    break
                except subprocess.TimeoutExpired:
                    if monitor:
                        query = subprocess.run(
                            ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
                            capture_output=True, text=True)
                        receipt["resource_checks"] += 1
                        if query.returncode:
                            receipt["concurrent_gpu_evidence"].append(dict(at=now(), gpu_query_failed=True))
                        else:
                            allowed = descendants(process.pid)
                            other = [int(s.strip()) for s in query.stdout.splitlines()
                                     if s.strip().isdigit() and int(s.strip()) not in allowed]
                            if other:
                                receipt["concurrent_gpu_evidence"].append(dict(at=now(), other_pids=other))
    except BaseException as e:
        receipt["error"] = repr(e)
        if process is not None and process.poll() is None:
            # Only terminate this experiment's own child on interruption.
            process.terminate()
            try:
                receipt["exit_code"] = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                receipt["own_child_still_running_pid"] = process.pid
        raise
    finally:
        receipt.update(elapsed_sec=time.perf_counter()-started, finished_at=now())
        save(out.with_suffix(".receipt.json"), receipt)
    if receipt["exit_code"]:
        raise RuntimeError("Command failed; inspect "+str(out))
    return receipt

def verify_runtime():
    manifest = read(ROOT/"runtime_manifest.json")
    for row in manifest["files"]:
        p = RUNTIME/row["path"]
        if digest(p) != row["sha256"]:
            raise RuntimeError("Runtime identity mismatch: "+row["path"])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--trt-seed", type=Path)
    ap.add_argument("--include-upstream", action="store_true")
    ap.add_argument("--reverse", action="store_true")
    args = ap.parse_args()
    if Path(args.run).name != args.run:
        raise ValueError("Single run name required")
    out = ROOT/"runs"/args.run
    out.mkdir(parents=True, exist_ok=False)
    state = dict(status="running", started_at=now(), pid=os.getpid(),
                 entries=dict(baseline=BASE, threeclass=NEW), completed=[],
                 scope="public local full inference; no hidden or full internal F1")
    save(out/"comparison_status.json", state)
    try:
        verify_runtime()
        inp = args.input.resolve()
        for row in read(ROOT/"public_input_manifest.json")["files"]:
            if digest(inp/row["path"]) != row["sha256"]:
                raise RuntimeError("Public input mismatch: "+row["path"])
        idle()
        for task in ("pingpang", "basketball"):
            call([sys.executable, "integrity.py", "--verify"], out/f"preflight/{task}_integrity.log", RUNTIME/task)
            call([sys.executable, "scripts/check_env.py"], out/f"preflight/{task}_environment.log", RUNTIME/task)
        call([sys.executable, "-c",
              "import torch,json; a=torch.ones((512,512),device='cuda'); b=a@a; torch.cuda.synchronize(); assert b[0,0].item()==512; print(json.dumps({'cuda':torch.cuda.device_count(),'torch':torch.__version__}))"],
             out/"preflight/gpu_compute.log")
        seed = args.trt_seed.resolve() if args.trt_seed else None
        if seed is None:
            warm = out/"warmup_not_timed"
            # Explicitly retained warm-up, not included in the two-arm comparison.
            call([sys.executable,"run.py","--input",inp,"--output",warm,
                  "--solution",BASE,"--decoder","gpu"], out/"warmup_console.log")
            if read(warm/"run_status.json")["status"] != "ok":
                raise RuntimeError("Warm-up did not finish")
            seed = warm/"trt_cache"
        if not seed.is_dir() or not any(seed.iterdir()):
            raise RuntimeError("No usable engine cache; do not compare cold vs warm")
        sequence = [("baseline", BASE), ("threeclass", NEW)]
        if args.include_upstream:
            sequence += [
                ("upstream", "participant.z_peak_reference_v001.solution:Solution"),
                ("combined", "participant.ds_unified_v001.combined:Solution")]
        if args.reverse:
            sequence.reverse()
        state["entries"] = dict(sequence)
        for arm, entry in sequence:
            idle()
            verify_runtime()
            dest = out/arm
            dest.mkdir()
            shutil.copytree(seed, dest/"trt_cache")
            save(dest/"invocation.json", dict(entry=entry, decoder="gpu", started_at=now()))
            receipt = call([sys.executable,"run.py","--input",inp,"--output",dest,
                            "--solution",entry,"--decoder","gpu","--timeout-sec","1200"],
                           out/f"{arm}_console.log", monitor=True)
            status = read(dest/"run_status.json")
            assert status["status"] == "ok" and status["validation"]["n_errors"] == 0
            assert status["totals"]["frames"] == 2109 and len(status["videos"]) == 15
            assert all(v["status"] == "ok" and not v.get("cpu_fallback") for v in status["videos"])
            assert status["timing"]["engine_build_sec"] == 0, "Timed engine rebuild"
            call([sys.executable, ROOT/"code/frozen_scorer.py",
                  "--manifest",inp/"manifest.json","--gt",inp/"gt_public.jsonl",
                  "--predictions",dest/"predictions.jsonl","--run-status",dest/"run_status.json",
                  "--output",dest/"score.json"],out/f"{arm}_scorer.log")
            state["completed"].append(dict(arm=arm, entry=entry,
                  process_sec=receipt["elapsed_sec"], performance=status["performance"],
                  timing=status["timing"], prediction_sha256=digest(dest/"predictions.jsonl"),
                  timing_uncontaminated=not receipt["concurrent_gpu_evidence"]))
            save(out/"comparison_status.json", state)
        verify_runtime()
        try:
            idle()
        except Exception as e:
            state["postflight_resource_warning"] = repr(e)
        state.update(status="complete", finished_at=now())
    except BaseException as e:
        state.update(status="failed", error=repr(e), finished_at=now())
        raise
    finally:
        save(out/"comparison_status.json", state)

if __name__ == "__main__":
    main()
