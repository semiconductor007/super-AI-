"""Fixed public-media CPU registration ABBA; no ball/table/lifting model calls."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import threading
import time
import traceback

import av
import cv2
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKAGE = EXP / "versions/v001/participant/pingpang/participant"
PARENT = ROOT / "experiments/20261104_event_expert_fusion"
RECEIPTS = PARENT / "runs/server_full_runtime_v001/collection_20261104T131305199550Z/extracted/runs/public15_v001/SPATIAL/event_expert_fusion"
PUBLIC = ROOT / "experiments/20261103_public15_baseline_prepare"
INDEX = PUBLIC / "data/public15_native_index_v001.json"
IDS = ("v000037", "v000095")
ORDER = (1, 2, 2, 1)
ABS_TOLERANCE = 1e-9
sys.path.insert(0, str(PACKAGE))
from reference_native_evidence_v001 import geometry


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def rss_bytes():
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes
        class MemoryCounters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("PeakWorkingSetSize", "WorkingSetSize",
                    "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        kernel, psapi = ctypes.WinDLL("kernel32", use_last_error=True), ctypes.WinDLL("psapi", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(MemoryCounters), wintypes.DWORD]
        values = MemoryCounters()
        values.cb = ctypes.sizeof(values)
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(values), values.cb):
            raise ctypes.WinError(ctypes.get_last_error())
        return int(values.WorkingSetSize)
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("No process RSS reading available")


def compare(a, b, path="rows"):
    """Status, methods, QC and identities exact; floats fixed absolute tolerance."""
    if isinstance(a, float) and isinstance(b, (float, int)):
        assert math.isfinite(a) and math.isfinite(b) and abs(a-b) <= ABS_TOLERANCE, path
        return abs(a-b)
    if isinstance(a, dict):
        assert isinstance(b, dict) and set(a) == set(b), path
        return max((compare(a[k], b[k], path + "." + k) for k in a), default=0.)
    if isinstance(a, list):
        assert isinstance(b, list) and len(a) == len(b), path
        return max((compare(x, y, f"{path}[{i}]") for i, (x, y) in enumerate(zip(a, b))), default=0.)
    assert type(a) is type(b) and a == b, path
    return 0.


def decode(clip, receipt):
    path = PUBLIC / "cache/public15" / clip["path"]
    assert sha(path) == clip["media_sha256"] == receipt["media_sha256"]
    grays, pts = {}, []
    rgb_digest, gray_digest = hashlib.sha256(), hashlib.sha256()
    cv2.setNumThreads(1)
    start = time.perf_counter()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for fid, frame in enumerate(container.decode(stream)):
            assert frame.pts is not None and frame.time_base is not None and not frame.is_corrupt
            value = float(frame.pts * frame.time_base)
            assert value == clip["pts_seconds"][fid]
            rgb = frame.to_ndarray(format="rgb24")
            assert rgb.shape == (clip["height"], clip["width"], 3)
            rgb_digest.update(rgb.tobytes(order="C"))
            gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540))
            grays[fid] = gray
            gray_digest.update(gray.tobytes(order="C"))
            pts.append(value)
    assert len(grays) == clip["frame_count"] == receipt["frame_count"]
    assert rgb_digest.hexdigest() == receipt["spatial_rgb_sequence_sha256"]
    return grays, dict(media_path=str(path), media_sha256=sha(path), frame_count=len(grays),
        rgb_sequence_sha256=rgb_digest.hexdigest(), gray_sequence_sha256=gray_digest.hexdigest(),
        decode_cache_seconds=time.perf_counter()-start,
        retained_gray_bytes=sum(x.nbytes for x in grays.values()))


def timed_registration(grays, reference, table, clip, workers):
    samples = [rss_bytes()]
    stop = threading.Event()
    def observe():
        while not stop.wait(.1):
            samples.append(rss_bytes())
    observer = threading.Thread(target=observe, name="registration_rss_observer")
    observer.start()
    tick, cpu = time.perf_counter(), time.process_time()
    try:
        rows = geometry.register_frames(grays, reference, table, clip["width"], clip["height"],
                                        list(grays), workers=workers)
    finally:
        wall, cpu = time.perf_counter()-tick, time.process_time()-cpu
        stop.set()
        observer.join()
        samples.append(rss_bytes())
    residual = [t.name for t in threading.enumerate() if t.name.startswith("spatial_registration")]
    assert not residual
    return rows, dict(workers=workers, cv_threads=cv2.getNumThreads(), registration_seconds=wall,
        process_cpu_seconds=cpu, sampled_rss_peak_bytes=max(samples), rss_before_bytes=samples[0],
        rss_after_bytes=samples[-1], rss_sample_interval_seconds=.1, rss_samples=len(samples),
        surviving_registration_threads=residual,
        methods=dict(Counter(r["registration_method"] for r in rows)),
        statuses=dict(Counter(r["status"] for r in rows)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    status = dict(started_utc=datetime.now(timezone.utc).isoformat(), pid=os.getpid(), command=sys.argv,
                  completed=False, exit_code=1, registration_runs_completed=0)
    save(args.output / "run_status.json", status)
    (args.output / "pid.txt").write_text(str(os.getpid()), encoding="ascii")
    try:
        receipts = {p.stem: read(p) for p in RECEIPTS.glob("*.json")}
        successful = sorted((r for r in receipts.values() if r["reference"]["status"] == "available"),
                            key=lambda r: (r["frame_count"], r["video_id"]))
        assert (successful[0]["video_id"], successful[-1]["video_id"]) == IDS
        index = {c["video_id"]: c for c in read(INDEX)["clips"]}
        sources = [Path(__file__), EXP / "protocol.json", INDEX,
            *[RECEIPTS / (vid + ".json") for vid in IDS],
            PACKAGE / "reference_native_evidence_v001/geometry.py",
            *sorted((PACKAGE / "reference_native_evidence_v001/vendor/g1").glob("*.py")),
            PACKAGE / "reference_native_evidence_v001/vendor/g1/motion_config.json"]
        plan = dict(selection="Shortest and longest public video with previous accepted reference; no GT or score selection",
            video_ids=list(IDS), frames=[index[v]["frame_count"] for v in IDS], order=list(ORDER),
            reference_frames={v: receipts[v]["reference"]["selected_frame_id"] for v in IDS},
            numeric_absolute_tolerance=ABS_TOLERANCE, numeric_relative_tolerance=0,
            nonnumeric_status_qc_identity="exact", worker_counts=[1, 2], cv_threads=1,
            frame_scope="All native frames of both videos, a fixed superset of prior confident requested frames; exact prior request IDs were not retained in public receipts",
            timing_scope="Local CPU registration only; decode/cache outside timed section; reference feature construction and thread pool lifecycle included",
            source_sha256={str(p.relative_to(ROOT)): sha(p) for p in sources})
        save(args.output / "frozen_plan.json", plan)
        videos = []
        for vid in IDS:
            clip, receipt = index[vid], receipts[vid]
            reference = receipt["reference"]["lifting_input"]
            grays, decoded = decode(clip, receipt)
            baseline, runs = None, []
            for number, workers in enumerate(ORDER):
                rows, cost = timed_registration(grays, reference["selected_frame_id"],
                                                reference["keypoints_xy"], clip, workers)
                save(args.output / vid / f"{number:02d}_workers{workers}_rows.json", rows)
                if baseline is None:
                    baseline = rows
                cost.update(max_numeric_difference=compare(baseline, rows), exactly_equal=baseline == rows,
                    rows=len(rows), execution_index=number)
                runs.append(cost)
                status["registration_runs_completed"] += 1
                save(args.output / "run_status.json", status)
                print(f"{vid} run {number+1}/4 workers={workers}: {cost['registration_seconds']:.3f}s, exact={cost['exactly_equal']}", flush=True)
            assert hashlib.sha256(b"".join(grays[f].tobytes(order="C") for f in sorted(grays))).hexdigest() == decoded["gray_sequence_sha256"]
            means = {str(w): statistics.mean(r["registration_seconds"] for r in runs if r["workers"] == w) for w in (1, 2)}
            videos.append(dict(video_id=vid, decoded_input=decoded, runs=runs, mean_seconds=means,
                local_registration_speed_ratio_1_over_2=means["1"]/means["2"],
                input_grays_unchanged=True, worker_threads_joined=True))
            grays.clear()
        totals = {str(w): sum(v["mean_seconds"][str(w)] for v in videos) for w in (1, 2)}
        report = dict(completed=True, videos=videos, pair_mean_total_seconds=totals,
            local_registration_speed_ratio_1_over_2=totals["1"]/totals["2"],
            all_rows_exact=all(r["exactly_equal"] for v in videos for r in v["runs"]),
            maximum_numeric_difference=max(r["max_numeric_difference"] for v in videos for r in v["runs"]),
            python=sys.version, opencv=cv2.__version__, numpy=np.__version__, pyav=av.__version__,
            parallel_framework=[s.strip() for s in cv2.getBuildInformation().splitlines() if "Parallel framework" in s],
            server_parent_opencv="4.11.0", frozen_plan_sha256=sha(args.output / "frozen_plan.json"),
            registration_runs=8, neural_model_calls=0, training_runs=0, scoring_runs=0,
            ssh_connections=0, protected33_used=False, full_video_inference_fps=None,
            limitations=["Two fixed public videos and local CPU do not establish server full-chain FPS",
                "RSS is sampled current-process working set; NumPy/OpenCV allocators may retain memory between ABBA runs",
                "No spatial evidence, table/3D result or event accuracy is recomputed by this test"])
        save(args.output / "report.json", report)
        status.update(completed=True, exit_code=0)
        print(json.dumps(dict(pair_mean_total_seconds=totals, all_rows_exact=report["all_rows_exact"],
            local_registration_speed_ratio=report["local_registration_speed_ratio_1_over_2"])), flush=True)
    except BaseException:
        status["error"] = traceback.format_exc()
        raise
    finally:
        status.update(finished_utc=datetime.now(timezone.utc).isoformat(), wall_seconds=time.perf_counter()-started)
        save(args.output / "run_status.json", status)
        (args.output / "exit_code.txt").write_text(str(status["exit_code"]) + "\n", encoding="ascii")


if __name__ == "__main__":
    main()
